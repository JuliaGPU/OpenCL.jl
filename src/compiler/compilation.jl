## gpucompiler interface

Base.@kwdef struct OpenCLCompilerParams <: AbstractCompilerParams
    # request a fixed sub-group width via `intel_reqd_sub_group_size`
    sub_group_size::Union{Nothing,Int} = nothing
    # optional features the target device supports, exposed to kernels via `has_feature`
    features::FeatureSet = zero(FeatureSet)
    # requested backend policy; kept here so the cache keys on it (the backends share a context)
    program_backend::Symbol = :auto
end

const OpenCLCompilerConfig = CompilerConfig{SPIRVCompilerTarget, OpenCLCompilerParams}
const OpenCLCompilerJob = CompilerJob{SPIRVCompilerTarget,OpenCLCompilerParams}

"""
    OpenCLResults

Cached compilation results for an OpenCL kernel job, managed by
`GPUCompiler.cached_results`. Fields are populated through the compile pipeline:
`obj` (SPIR-V bytes) + `entry` + `device_rng` + `exception_sites` after codegen, and
`kernels` after the session-local link onto an OpenCL context. The first four are
session-portable
(cached through precompilation, except when GPUCompiler marks the job
session-dependent and wipes its entries before image serialization); `kernels` is
session-local and never populated during precompilation. `obj === nothing`
identifies a job that has not been compiled yet.

`kernels` is a small linear cache of `(cl.Context, cl.Kernel)` pairs. The cache partition
already covers everything that affects codegen via `GPUCompiler.cache_owner`, so the only
runtime-visible dimension left is the OpenCL context that owns the linked `cl.Kernel`.
A linear scan with `===` is fastest in the common case (n=1) and stays cheap for the
rare workload that bounces between a handful of contexts on the same device.
"""
mutable struct OpenCLResults
    obj::Union{Nothing, Vector{UInt8}}                   # SPIR-V binary
    entry::Union{Nothing, String}
    device_rng::Bool
    exception_sites::Vector{GPUCompiler.ExceptionSite}   # what the kernel can throw
    kernels::Vector{Tuple{cl.Context, cl.Kernel}}        # session-local; linear-scanned
    OpenCLResults() = new(nothing, nothing, false, GPUCompiler.ExceptionSite[],
                          Tuple{cl.Context, cl.Kernel}[])
end

GPUCompiler.runtime_module(::CompilerJob{<:Any,OpenCLCompilerParams}) = OpenCL
GPUCompiler.uses_exception_sites(::CompilerJob{<:Any,OpenCLCompilerParams}) = true

# SPIR-V doesn't support 128-bit integers, so keep 64-bit integer math (e.g. `Rational`
# comparisons) that Base computes with them out of Int128. Some of Base's exceptions format
# their message with `string`, which doesn't compile, so throw those with a constant message.
function GPUCompiler.method_tables(job::OpenCLCompilerJob)
    if job.config.target.supports_fp64
        (method_table, SPIRVIntrinsics.method_table, GPUToolbox.Overlays.int128_overrides,
         GPUToolbox.Overlays.throw_overrides)
    else
        # keep single-precision math that Base computes in Float64 out of double precision
        (method_table, SPIRVIntrinsics.method_table, GPUToolbox.Overlays.float64_overrides,
         GPUToolbox.Overlays.int128_overrides, GPUToolbox.Overlays.throw_overrides)
    end
end

# filter out OpenCL built-ins
# TODO: eagerly lower these using the translator API
GPUCompiler.isintrinsic(job::OpenCLCompilerJob, fn::String) =
    invoke(GPUCompiler.isintrinsic,
           Tuple{CompilerJob{SPIRVCompilerTarget}, typeof(fn)},
           job, fn) ||
    in(fn, known_intrinsics) ||
    let SPIRVIntrinsicsSIMDExt = Base.get_extension(SPIRVIntrinsics, :SPIRVIntrinsicsSIMDExt)
        SPIRVIntrinsicsSIMDExt !== nothing && in(fn, SPIRVIntrinsicsSIMDExt.known_intrinsics)
    end ||
    contains(fn, "__spirv_")

GPUCompiler.kernel_state_type(::OpenCLCompilerJob) = KernelState

function GPUCompiler.finish_module!(@nospecialize(job::OpenCLCompilerJob),
                                    mod::LLVM.Module, entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CompilerJob{SPIRVCompilerTarget}, LLVM.Module, LLVM.Function},
                   job, mod, entry)

    sg_size = job.config.params.sub_group_size
    if sg_size !== nothing
        entry.metadata["intel_reqd_sub_group_size"] = MDNode([ConstantInt(Int32(sg_size))])
    end

    # materialize the feature bitset for `has_feature`, if the kernel referenced it. A constant
    # initializer plus private linkage lets the optimizer fold the loads and drop the global, so it
    # never reaches SPIR-V.
    gv = get(mod.globals, "__opencl_feature_bitset", nothing)
    if gv !== nothing
        gv.initializer = ConstantInt(LLVM.Int64Type(), job.config.params.features)
        gv.linkage = LLVM.Linkage.Private
        gv.constant = true
    end

    # if this kernel uses our RNG, we should prime the shared state.
    # XXX: these transformations should really happen at the Julia IR level...
    if haskey(mod.functions, "julia.opencl.random_keys") && job.config.kernel
        # insert call to `initialize_rng_state`
        f = initialize_rng_state
        ft = typeof(f)
        tt = Tuple{}

        # create a deferred compilation job for `initialize_rng_state`. it is an overlay, so
        # look it up in the job's method tables.
        src = GPUCompiler.generic_methodinstance(
            ft, tt, job.world; method_table_view=GPUCompiler.method_table_view(job))
        cfg = CompilerConfig(job.config; kernel=false, name=nothing)
        rng_job = CompilerJob(src, cfg, job.world)

        # call `initialize_rng_state()` in a new entry block. it returns nothing: inferring
        # its return type natively would leave host code for it in sysimages.
        top_bb = entry.entry
        bb = BasicBlock(LLVM.before(top_bb), "initialize_rng")
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(bb))
            subprogram = entry.subprogram
            if subprogram !== nothing
                loc = DILocation(0, 0, subprogram)
                builder.debug_location = loc
            end

            llvm_ft = LLVM.FunctionType(LLVM.VoidType())
            fptr = GPUCompiler.deferred_codegen!(builder, rng_job)
            fptr = pointercast!(builder, fptr, LLVM.PointerType(llvm_ft))
            call!(builder, llvm_ft, fptr)
            br!(builder, top_bb)

            # note the use of the device-side RNG in this kernel
            push!(entry.function_attributes, StringAttribute("julia.opencl.rng", ""))
        end
    end

    relocate_constant_globals!(mod)
    return entry
end

# Mesa (rusticl) rejects SPIR-V initializers on CrossWorkgroup variables ("Initializer for
# CrossWorkgroup variable not yet supported in Mesa"), but accepts them on UniformConstant ones,
# i.e. OpenCL's constant memory. Constant globals end up in CrossWorkgroup, the module's default
# global address space, so `relocate_constant_globals!` moves the ones that are only read to
# UniformConstant: the strings GPUCompiler hands to the exception runtime (`report_exception`
# & co), which the runtime takes from UniformConstant, and constant data Julia emits, e.g. the
# padding bytes of aggregates that get copied from a `_j_const` global.
GPUCompiler.runtime_cstring_type(::OpenCLCompilerJob) = LLVMPtr{Cchar, AS.UniformConstant}

function GPUCompiler.finish_ir!(@nospecialize(job::OpenCLCompilerJob), mod::LLVM.Module,
                                entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_ir!,
                   Tuple{CompilerJob{SPIRVCompilerTarget}, LLVM.Module, LLVM.Function},
                   job, mod, entry)

    # (again, for constant data whose other uses the optimizer removed)
    relocate_constant_globals!(mod)
    return entry
end

# is the memory `val` points to only read, through loads and memory copies, or handed to the
# runtime as a UniformConstant pointer?
function only_read(val::LLVM.Value)
    for use in val.uses
        user = use.user
        if (user isa ConstantExpr || user isa Instruction) &&
           user.opcode == LLVM.API.LLVMAddrSpaceCast
            user.value_type.addrspace == AS.UniformConstant || return false
        elseif (user isa ConstantExpr || user isa Instruction) &&
               user.opcode == LLVM.API.LLVMGetElementPtr
            # (as the base pointer, not an index)
            use.operand_index == 1 && only_read(user) || return false
        elseif user isa LLVM.LoadInst
            continue
        elseif user isa LLVM.CallInst && is_memory_copy(user)
            # (as the source only)
            use.argument_index == 2 || return false
        else
            return false
        end
    end
    return true
end

function is_memory_copy(call::LLVM.CallInst)
    f = call.called_function
    f isa LLVM.Function && isintrinsic(f) || return false
    name = Intrinsic(f).name
    return name in ("llvm.memcpy", "llvm.memcpy.inline", "llvm.memmove")
end

function relocate_constant_globals!(mod::LLVM.Module)
    for gv in collect(mod.globals)
        gv.value_type.addrspace == AS.CrossWorkgroup || continue
        gv.constant || continue
        init = gv.initializer
        init === nothing && continue
        !isempty(gv.uses) && only_read(gv) || continue

        new_gv = GlobalVariable(mod, gv.global_value_type, "", AS.UniformConstant)
        new_gv.initializer = init
        new_gv.linkage = gv.linkage
        new_gv.constant = true
        new_gv.unnamed_addr = gv.unnamed_addr
        new_gv.alignment = gv.alignment

        # rebuild the reads on the new global, which needs instructions in place of the
        # constant expressions (the address-space casts excepted, which become the new global)
        convert_users_to_instructions!([gv])
        @dispose builder=IRBuilder() begin
            retarget_reads!(builder, mod, gv, new_gv)
        end
        remove_dead_constant_users!(gv)

        gv_name = gv.name
        erase!(gv)
        new_gv.name = gv_name
    end
    return
end

# replace `old` by `new`, a pointer to the same memory in another address space, in the reads
# `only_read` accepts
function retarget_reads!(builder::IRBuilder, mod::LLVM.Module, old::LLVM.Value,
                         new::LLVM.Value)
    for use in collect(old.uses)
        user = use.user
        if user.opcode == LLVM.API.LLVMAddrSpaceCast
            replace_uses!(user, new)
            user isa Instruction && erase!(user)
        elseif user isa LLVM.LoadInst
            user.operands[1] = new
        elseif user isa LLVM.GetElementPtrInst
            position!(builder, LLVM.before(user))
            indices = collect(user.operands)[2:end]
            gep = user.inbounds ?
                inbounds_gep!(builder, user.source_element_type, new, indices) :
                gep!(builder, user.source_element_type, new, indices)
            retarget_reads!(builder, mod, user, gep)
            erase!(user)
        elseif user isa LLVM.CallInst
            # memory copies are overloaded on the pointer types, so call the right one
            args = collect(user.arguments)
            args[2] = new
            ft = LLVM.FunctionType(LLVM.return_type(user.called_type),
                                   LLVMType[arg.value_type for arg in args])
            f = LLVM.Function(mod, Intrinsic(user.called_function), ft)
            position!(builder, LLVM.before(user))
            call!(builder, ft, f, args)
            erase!(user)
        else
            error("Unexpected use of a relocated constant global: $user")
        end
    end
    return
end

function GPUCompiler.finish_linked_module!(@nospecialize(job::OpenCLCompilerJob), mod::LLVM.Module)
    for f in GPUCompiler.kernels(mod)
        kernel_intrinsics = Dict(
            "julia.opencl.random_keys" => (; name = "random_keys", typ = LLVMPtr{UInt32, AS.Workgroup}),
            "julia.opencl.random_counters" => (; name = "random_counters", typ = LLVMPtr{UInt32, AS.Workgroup}),
        )
        GPUCompiler.add_input_arguments!(job, mod, f, kernel_intrinsics)
    end

    # (before GPUCompiler lowers the synchronization scopes, also covering the runtime)
    if !feature_supported(job.config.params.features, :all_devices_atomic_scope)
        narrow_system_syncscopes!(mod)
    end
    return
end

# LLVM's default synchronization scope, the system one, becomes SPIR-V's CrossDevice scope,
# which devices without the all-devices atomic scope don't support (e.g., Mesa's rusticl fails
# to build kernels that use it). Atomics and fences that use it, like the ones UnsafeAtomics
# emits by default, can't synchronize with anything beyond the device there anyway, so narrow
# them to the device scope, keeping the memory the scope names (see GPUCompiler's
# `split_syncscope`).
function narrow_system_syncscopes!(mod::LLVM.Module)
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.AtomicInst && LLVM.isatomic(inst) || continue
        name = inst.syncscope.name
        i = findfirst("-mem-", name)
        scope, memory = i === nothing ? (name, "") : (name[1:first(i)-1], name[first(i):end])
        scope in ("system", "") || continue
        inst.syncscope = "device" * memory
    end
    return
end

## compiler implementation (configure, compile, and link)

# cache of compiler configurations, per device (but additionally configurable via kwargs)
const _toolchain = Ref{Any}()
const _compiler_configs = Dict{UInt, OpenCLCompilerConfig}()
const compiler_config_lock = ReentrantLock()
function compiler_config(dev::cl.Device; kwargs...)
    # key on the policy, not the resolved backend: resolving queries the device, so defer it to link
    backend = program_backend()
    # (as a `NamedTuple`: hashing the `Pairs` boxes each value, on every launch)
    h = hash(dev, hash(backend, hash(values(kwargs))))
    return Base.@lock compiler_config_lock begin
        get!(_compiler_configs, h) do
            _compiler_config(dev, backend; kwargs...)
        end
    end
end
@inline _sub_group_size(dev) = "cl_intel_required_subgroup_size" in dev.extensions ? cl.sub_group_size(dev) : nothing

const SPIRV_VERSION = v"1.4"

# identify the driver that will consume the SPIR-V, so that GPUCompiler can work around its bugs
function spirv_driver(dev::cl.Device)
    vendor = dev.platform.vendor
    if occursin("pocl", vendor)
        :pocl
    elseif occursin("NVIDIA", vendor)
        :nvidia
    elseif occursin("Intel", vendor) && dev.device_type === :gpu
        # Intel's CPU runtime uses a different compiler than the GPU driver (NEO, with IGC)
        :intel
    else
        :generic
    end
end

@noinline function _compiler_config(dev, backend; kernel=true, name=nothing, always_inline=false,
                                     debug_level=Base.JLOptions().debug_level,
                                     sub_group_size::Union{Nothing,Int}=_sub_group_size(dev),
                                     extensions::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                                     atomics::Union{Nothing,SPIRVAtomics}=nothing,
                                     kwargs...)
    supports_fp16 = "cl_khr_fp16" in dev.extensions
    supports_fp64 = "cl_khr_fp64" in dev.extensions
    features = device_features(dev)

    # programs on the OpenCL C source backend go through spirv2clc
    source = backend === :opencl || !("cl_khr_il_program" in dev.extensions)
    if source
        # spirv2clc does not implement the SPV_EXT_shader_atomic_float_min_max capabilities,
        # so don't report them
        features &= ~(feature_bit(:fp32_atomic_min_max) | feature_bit(:fp64_atomic_min_max))
    end

    if atomics === nothing
        atomics = device_atomics(dev; source)
    end

    if sub_group_size !== nothing && !("cl_intel_required_subgroup_size" in dev.extensions)
        error("Device does not support cl_intel_required_subgroup_size")
    end

    # `BFloat16` loads, stores and conversions; GPUCompiler widens the arithmetic to `float`.
    # (spirv2clc has no bfloat16 support.)
    supports_bfloat16 = !source && "SPV_KHR_bfloat16" in dev.spirv_extensions
    if supports_bfloat16
        extensions = union(something(extensions, String[]), ["SPV_KHR_bfloat16"])
    end

    # GPUCompiler adds the extensions that the atomics need
    spirv_ext = extensions === nothing ? "" : join(("+$ext" for ext in extensions), ",")

    # create GPUCompiler objects
    target = SPIRVCompilerTarget(; version=SPIRV_VERSION, supports_fp16, supports_fp64,
                                   supports_bfloat16,
                                   validate=true, extensions=spirv_ext, atomics,
                                   backend=llvm_to_spirv_backend,
                                   driver=spirv_driver(dev), kwargs...)
    params = OpenCLCompilerParams(; sub_group_size, features, program_backend=backend)
    CompilerConfig(target, params; kernel, name, always_inline, debug_level)
end

# run inference + LLVM codegen + SPIR-V emission. returns `(obj, entry, device_rng,
# exception_sites)`, all session-portable so they survive precompilation when stored on a cached `CodeInstance`.
const compilations = Threads.Atomic{Int}(0)
function compile_to_obj(@nospecialize(job::CompilerJob))
    Threads.atomic_add!(compilations, 1)

    # the IR is only valid within the block: return plain data
    GPUCompiler.compile(:obj, job) do obj, meta
        entry = meta.entry.name
        device_rng = haskey(meta.entry.function_attributes, "julia.opencl.rng")
        (; obj, entry, device_rng, meta.exception_sites)
    end
end

"""
    OpenCL.llvm_to_spirv_backend :: Symbol

The backend used to compile LLVM IR to SPIRV (`:llvm` (default), or `:khronos`). This is a
load-time preference, as compiler configurations are cached across compilations:

```julia
using OpenCL, Preferences
set_preferences!(OpenCL, "llvm_to_spirv_backend" => "khronos")
```

Changing it requires restarting Julia. The `:khronos` backend additionally requires
`SPIRV_LLVM_Translator_jll` (or `SPIRV_LLVM_Translator_unified_jll`) to be loaded.
"""
const llvm_to_spirv_backend = let backend = @load_preference("llvm_to_spirv_backend", "llvm")
    backend in ("llvm", "khronos") ||
        error("Invalid LLVM to SPIRV backend '$backend' requested (expected \"llvm\" or \"khronos\")")
    Symbol(backend)
end

# How kernels are fed to the driver:
# - `:auto`   — SPIR-V (clCreateProgramWithIL) when the device supports IL programs, otherwise
#               OpenCL C source translated from the SPIR-V via spirv2clc.
# - `:spirv`  — always SPIR-V IL; error if the device doesn't support it.
# - `:opencl` — always OpenCL C source. Useful to exercise pocl's source path on a device that
#               also supports IL.
# Task-local, like `cl.device`/`cl.queue`; `resolve_program_backend` maps it to a concrete backend.

"""
    program_backend() -> Symbol

The requested program backend for the current task (`:auto`, `:spirv`, or `:opencl`).
"""
program_backend() = get(task_local_storage(), :CLProgramBackend, :auto)::Symbol

"""
    program_backend!(mode::Symbol)
    program_backend!(f::Function, mode::Symbol)

Select how kernels are fed to the driver for the current task: `:auto` (default), `:spirv` (SPIR-V
IL), or `:opencl` (OpenCL C source). The second form applies `mode` only for the duration of `f`.
"""
function program_backend!(mode::Symbol)
    mode in (:auto, :spirv, :opencl) ||
        throw(ArgumentError("invalid program backend $mode (expected :auto, :spirv or :opencl)"))
    task_local_storage(:CLProgramBackend, mode)
    return mode
end

function program_backend!(f::Base.Callable, mode::Symbol)
    old = program_backend()
    program_backend!(mode)
    try
        f()
    finally
        program_backend!(old)
    end
end

# Map the policy to a concrete backend for `dev`. Done in `link`, off the per-launch path.
function resolve_program_backend(dev::cl.Device, mode::Symbol = program_backend())
    mode === :opencl && return :opencl
    mode in (:auto, :spirv) ||
        throw(ArgumentError("invalid program backend $mode (expected :auto, :spirv or :opencl)"))
    if "cl_khr_il_program" in dev.extensions
        return :spirv
    elseif mode === :spirv
        error("Device '$(dev.name)' does not support SPIR-V IL programs")
    else  # :auto
        @warn "Device '$(dev.name)' lacks IL support; using OpenCL C translation." maxlog=1 _id=Symbol(dev.name)
        return :opencl
    end
end

# Dump compilation artifacts (`extension => data` pairs sharing one random base name, e.g.
# `dump_artifacts(".spv" => spv, ".cl" => src)`) to a directory for later inspection. The
# directory is `JULIA_OPENCL_DUMP_DIR` if set, else `$RUNNER_TEMP/opencl-compilation-dumps` on
# GitHub Actions, else `tempdir()`. On CI the files are surfaced as downloadable artifacts
# (`buildkite-agent artifact upload`, or a GitHub Actions `::notice`). Returns the written paths.
function dump_artifacts(artifacts::Pair{String}...)
    on_github = get(ENV, "GITHUB_ACTIONS", "false") == "true"
    dir = if haskey(ENV, "JULIA_OPENCL_DUMP_DIR")
        mkpath(ENV["JULIA_OPENCL_DUMP_DIR"])
    elseif on_github
        mkpath(joinpath(get(ENV, "RUNNER_TEMP", tempdir()), "opencl-compilation-dumps"))
    else
        tempdir()
    end
    stem = tempname(dir; cleanup=false)

    paths = String[]
    for (ext, data) in artifacts
        path = stem * ext
        write(path, data)
        push!(paths, path)
    end

    if parse(Bool, get(ENV, "BUILDKITE", "false"))
        for path in paths
            run(`buildkite-agent artifact upload $path`)
        end
    elseif on_github
        println("::notice title=OpenCL compilation dump::wrote $(join(basename.(paths), ", ")) to $dir")
    end

    return paths
end

# Matches SPIRV2CLCTranslateOptions in libspirv2clc.h.
struct SPIRV2CLCTranslateOptions
    spirv_major::Cuint
    spirv_minor::Cuint
    opencl_version::Cuint
end

function spirv2clc_diagnostic(severity::Cint, message::Cstring, context::Ptr{Cvoid})
    diagnostics = unsafe_pointer_to_objref(context)::Vector{Tuple{Cint,String}}
    push!(diagnostics, (severity, unsafe_string(message)))
    return nothing
end

function translate_spirv(spirv::Vector{UInt8}, spirv_version::VersionNumber,
                         clc_version::VersionNumber)
    options = SPIRV2CLCTranslateOptions(spirv_version.major, spirv_version.minor,
                                      100 * clc_version.major + 10 * clc_version.minor)
    source = Ref{Cstring}(C_NULL)
    message = Ref{Cstring}(C_NULL)
    diagnostics = Tuple{Cint,String}[]
    handler = @cfunction(spirv2clc_diagnostic, Cvoid, (Cint, Cstring, Ptr{Cvoid}))
    try
        status = GC.@preserve diagnostics ccall(
            (:SPIRV2CLCTranslate, spirv2clc_jll.libspirv2clc), Cint,
            (Ptr{UInt8}, Csize_t, Ref{SPIRV2CLCTranslateOptions}, Ptr{Cvoid}, Ptr{Cvoid},
             Ref{Cstring}, Ref{Cstring}),
            spirv, length(spirv), options, handler, pointer_from_objref(diagnostics),
            source, message)
        # Errors are included in the returned failure message. Log other diagnostics only
        # after returning from C, so a Julia logger cannot throw across the C++ frames.
        for (severity, text) in diagnostics
            if severity == 1
                @warn text
            elseif severity == 2
                @info text
            end
        end
        if status != 0
            log = message[] == C_NULL ? "Unknown translation error" : unsafe_string(message[])
            spv_file, = dump_artifacts(".spv" => spirv)
            error("Failed to translate SPIR-V to OpenCL C source code:\n$(log)\n" *
                  "If you think this is a bug, please file an issue and attach $spv_file")
        end
        return unsafe_string(source[])
    finally
        ccall((:SPIRV2CLCDisposeMessage, spirv2clc_jll.libspirv2clc), Cvoid,
              (Cstring,), source[])
        ccall((:SPIRV2CLCDisposeMessage, spirv2clc_jll.libspirv2clc), Cvoid,
              (Cstring,), message[])
    end
end

# link the SPIR-V bytes into a session-local `cl.Kernel` on the active context.
function link_kernel(@nospecialize(job::CompilerJob), obj::Vector{UInt8}, entry::String)
    spirv_bitcode = obj
    clc_source = nothing
    build_options = String[]

    dev = cl.device()
    backend = resolve_program_backend(dev, job.config.params.program_backend)

    prog = if backend === :spirv
        cl.Program(; il=spirv_bitcode)
    else
        clc_version = source_opencl_c_version(dev)
        cl_std = "CL$(clc_version.major).$(clc_version.minor)"

        clc_source = translate_spirv(spirv_bitcode, job.config.target.version, clc_version)
        push!(build_options, "-cl-std=$cl_std")
        cl.Program(; source=clc_source)
    end

    # Julia's Float32 `/` and `sqrt` are correctly rounded, but OpenCL allows them 2.5 and
    # 3 ulp of error unless the program opts out. NVIDIA uses that freedom, so `x / x` can
    # be `prevfloat(1f0)` there.
    if cl.single_fp_config(dev).correctly_rounded_divide_sqrt
        push!(build_options, "-cl-fp32-correctly-rounded-divide-sqrt")
    end

    # optionally dump the artifacts of every kernel (e.g. to debug a runtime miscompile)
    if haskey(ENV, "JULIA_OPENCL_DUMP_DIR")
        clc_source === nothing ? dump_artifacts(".spv" => spirv_bitcode) :
                                 dump_artifacts(".spv" => spirv_bitcode, ".cl" => clc_source)
    end

    try
        cl.build!(prog; options=join(build_options, " "))
    catch e
        files = clc_source === nothing ?
            dump_artifacts(".spv" => spirv_bitcode) :
            dump_artifacts(".spv" => spirv_bitcode, ".cl" => clc_source)

        # `build!` already renders the source and build log; keep that and point at the artifacts
        msg = sprint(showerror, e)
        msg *= "\nIf you think this is a bug, please file an issue and attach $(join(files, " and "))"
        error(msg)
    end
    return cl.Kernel(prog, entry)
end
