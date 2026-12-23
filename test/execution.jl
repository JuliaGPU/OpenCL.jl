using SPIRV_LLVM_Translator_jll
using IOCapture
using KernelAbstractions
using StaticArrays: MVector

struct CapturedArray{A}
    array::A
end
OpenCL.Adapt.@adapt_structure CapturedArray

function (f::CapturedArray)()
    @inbounds f.array[1] = 7
    return
end

@testset "@opencl" begin

dummy() = nothing

@test_throws UndefVarError @opencl undefined()
@test_throws MethodError @opencl dummy(1)


@testset "launch configuration" begin
    @opencl dummy()

    global_size = 1
    @opencl global_size dummy()
    @opencl global_size=1 dummy()
    @opencl global_size=(1,1) dummy()
    @opencl global_size=(1,1,1) dummy()

    local_size = 1
    @opencl global_size local_size dummy()
    @opencl global_size=1 local_size=1 dummy()
    @opencl global_size=(1,1) local_size=(1,1) dummy()
    @opencl global_size=(1,1,1) local_size=(1,1,1) dummy()

    @test_throws ArgumentError @opencl global_size=(1,) local_size=(1,1) dummy()
    @test_throws InexactError @opencl global_size=(-2) dummy()
    @test_throws InexactError @opencl local_size=(-2) dummy()
end

@testset "launch=false" begin
    # XXX: how are svm_pointers handled here?
    k = @opencl launch=false dummy()
    k()
    k(; global_size=1)

    function captured_kernel()
        array = CLArray(Int32[0])
        owner = WeakRef(array)
        kernel = @opencl launch=false CapturedArray(array)()
        return kernel, owner
    end

    kernel, owner = captured_kernel()
    GC.gc(true)
    @test owner.value !== nothing

    queue = cl.CmdQueue()
    cl.queue!(queue) do
        kernel()
        @test owner.value.data[].queue === queue
        cl.finish(queue)
    end
    @test Array(owner.value) == Int32[7]
end

@testset "inference" begin
    foo() = @opencl dummy()
    @inferred foo()

    # with arguments, we call OpenCL.kernel_convert
    kernel(a) = return
    bar(a) = @opencl kernel(a)
    @inferred bar(CLArray([1]))

    # also with 32 or more arguments, where `map` over a tuple isn't inferred
    many(args...) = return
    baz(args) = @opencl many(args...)
    @inferred baz(ntuple(_ -> CLArray([1]), 40))

    # keyword-argument handling relies on concrete evaluation of helpers that grow
    # arrays, which our overlays of error paths must not inhibit
    function range_kernel(a)
        a[1] = last(range(1; step=2, length=3))
        return
    end
    a = CLArray([0])
    @opencl range_kernel(a)
    @test Array(a) == [5]
end


@testset "reflection" begin
    OpenCL.code_lowered(dummy, Tuple{})
    OpenCL.code_typed(dummy, Tuple{})
    OpenCL.code_warntype(devnull, dummy, Tuple{})
    OpenCL.code_llvm(devnull, dummy, Tuple{})
    OpenCL.code_native(devnull, dummy, Tuple{})

    @device_code_lowered @opencl dummy()
    @device_code_typed @opencl dummy()
    @device_code_warntype io=devnull @opencl dummy()
    @device_code_llvm io=devnull @opencl dummy()
    @device_code_native io=devnull @opencl dummy()

    mktempdir() do dir
        @device_code dir=dir @opencl dummy()
    end

    @test_throws ErrorException @device_code_lowered nothing

    # make sure kernel name aliases are preserved in the generated code
    @test occursin("dummy", sprint(io->(@device_code_llvm io=io optimize=false @opencl dummy())))
    @test occursin("dummy", sprint(io->(@device_code_llvm io=io @opencl dummy())))
    @test occursin("dummy", sprint(io->(@device_code_native io=io @opencl dummy())))

    # make sure invalid kernels can be partially reflected upon
    let
        invalid_kernel() = throw()
        @test_throws OpenCL.InvalidIRError @opencl invalid_kernel()
        @test_throws OpenCL.InvalidIRError IOCapture.capture() do
            @device_code_warntype @opencl invalid_kernel()
        end
        c = IOCapture.capture() do
            try
                @device_code_warntype @opencl invalid_kernel()
            catch
            end
        end
        @test occursin("Body::Union{}", c.output)
    end

    # set name of kernel
    @test occursin("mykernel", sprint(io->(@device_code_llvm io=io begin
        @opencl name="mykernel" dummy()
    end)))

    @test OpenCL.return_type(identity, Tuple{Int}) === Int
    @test OpenCL.return_type(sin, Tuple{Float32}) === Float32
    @test OpenCL.return_type(getindex, Tuple{CLDeviceArray{Float32,1,AS.CrossWorkgroup},Int32}) === Float32
    @test OpenCL.return_type(getindex, Tuple{Base.RefValue{Integer}}) === Integer
end

@testset "method redefinition" begin
    # kernel lookups are cached per signature; a method added after the first launch must
    # still be picked up by later launches in a newer world
    @eval redefined_kernel(a, x::Number) = (@inbounds a[1] = 1; return)
    a = CLArray([0])
    invokelatest() do
        @opencl redefined_kernel(a, 42)
    end
    @test Array(a)[1] == 1

    @eval redefined_kernel(a, x::Int) = (@inbounds a[1] = 2; return)
    invokelatest() do
        @opencl redefined_kernel(a, 42)
    end
    @test Array(a)[1] == 2

    @eval redefined_kernel(a, x::Int) = (@inbounds a[1] = 3; return)
    invokelatest() do
        @opencl redefined_kernel(a, 42)
    end
    @test Array(a)[1] == 3
end

@testset "mutated compiler options" begin
    # the kernel lookup compares the options' current values
    options_kernel() = return
    extensions = String[]
    k1 = @opencl launch=false extensions=extensions options_kernel()
    push!(extensions, "SPV_KHR_expect_assume")
    k2 = @opencl launch=false extensions=extensions options_kernel()
    @test k1.fun !== k2.fun
end

@testset "program backend switch" begin
    # the kernel lookup depends on the task-local program backend
    if "cl_khr_il_program" in cl.device().extensions
        backend_kernel() = return
        for mode in (:spirv, :opencl, :spirv)
            if mode === :opencl && OpenCL.source_opencl_c_version(cl.device()) > v"3.0"
                # spirv2clc only translates to OpenCL C up to 3.0. Once a release supports
                # newer versions this becomes an unexpected pass: revert to the plain test.
                @test_broken try
                    OpenCL.program_backend!(mode) do
                        k = @opencl launch=false backend_kernel()
                        k.fun.program.source !== nothing
                    end
                catch err
                    occursin("unsupported OpenCL C version", sprint(showerror, err)) || rethrow()
                    false
                end
                continue
            end
            OpenCL.program_backend!(mode) do
                k = @opencl launch=false backend_kernel()
                @test (k.fun.program.source === nothing) == (mode === :spirv)
            end
        end
    end
end

end

###############################################################################

@testset "argument passing" begin

function memset(a, val)
    gid = get_global_id(1)
    @inbounds a[gid] = val
    return
end

a = CLArray{Int}(undef, 10)
@opencl global_size=length(a) memset(a, 42)
@test all(Array(a) .== 42)

@testset "CPU array argument" begin
    kernel(a) = return
    a_dev = CLArray([1f0])
    b = [1f0]
    for f in (() -> @opencl(kernel(b)), () -> a_dev .+ b)
        err = try f(); nothing catch err; err end
        @test err isa ArgumentError
        @test occursin("CLArray", sprint(showerror, err))
    end
end

end

# a scalar field inserted before a nested one used to be lost on Intel's GPU driver (#502)
struct FlagFirst
    valid::Bool
    value::Tuple{Float32, Int32}
end

@testset "nested aggregates" begin

function store_flag_first(out, x)
    i = get_global_id()
    @inbounds out[i] = FlagFirst(x[i] >= 0, (x[i], Int32(i)))
    return
end

function reduce_flag_first(out, x)
    i = get_global_id()
    acc = (false, (0f0, Int32(0)))
    for j in 1:length(x)
        @inbounds v = x[j] * i
        if !acc[1] || v > acc[2][1]
            acc = (true, (v, Int32(j)))
        end
    end
    @inbounds out[i] = acc
    return
end

x = Float32[0.5, 1.5, 2.5, 3.5]
dx = CLArray(x)

out = CLArray{FlagFirst}(undef, length(x))
@opencl global_size=length(x) store_flag_first(out, dx)
@test Array(out) == [FlagFirst(true, (x[i], Int32(i))) for i in 1:length(x)]

out = CLArray{Tuple{Bool, Tuple{Float32, Int32}}}(undef, length(x))
@opencl global_size=length(x) reduce_flag_first(out, dx)
@test Array(out) == [(true, (x[end] * i, Int32(length(x)))) for i in 1:length(x)]

end

@kernel cpu=false function partial_workgroup_localmem!(out, pred, @Const(v))
    temp = @localmem Int8 (1,)
    i = @index(Global, Linear)

    temp[1] = 0
    @synchronize()

    if pred(v[i])
        temp[1] = 1
    end

    @synchronize()
    if temp[1] != 0
        out[1] = 1
    end
end

@testset "partial workgroup local memory" begin
    backend = OpenCLBackend()
    v = CLArray(zeros(Float32, 16))

    # The old PoCL lowering was nondeterministic across launches.
    for _ in 1:10
        out = KernelAbstractions.zeros(backend, Int8, 1)
        partial_workgroup_localmem!(backend, 256)(out, x -> x < 0, v; ndrange=length(v))
        KernelAbstractions.synchronize(backend)
        @test only(Array(out)) == 0
    end
end

@kernel cpu=false unsafe_indices=true function scatter_partial_workgroup!(
    dest, src, offsets,
)
    @uniform N = @groupsize()[1]
    values = @localmem eltype(src) (N,)
    digits = @localmem UInt32 (N,)
    bases = @localmem UInt32 (256,)

    group = Int(@index(Group, Linear)) - 1
    lane = Int(@index(Local, Linear)) - 1
    len = Int(length(src))
    groups = Int(length(offsets)) ÷ 256
    i = group * Int(N) + lane

    if i < len
        values[lane + 1] = src[i + 1]
    end
    j = lane
    while j < 256
        bases[j + 1] = offsets[j * groups + group + 1]
        j += Int(N)
    end
    @synchronize()

    digit = UInt32(i < len ? values[lane + 1] & 0xff : 0)
    digits[lane + 1] = digit
    @synchronize()

    if i < len
        rank = UInt32(0)
        for j in UInt32(1):UInt32(lane)
            rank += UInt32(digits[j] == digit)
        end
        dest[Int(bases[digit + 1]) + Int(rank) + 1] = values[lane + 1]
    end
end

@testset "partial workgroup scatter" begin
    backend = OpenCLBackend()
    input = UInt32[1, 0, 0]
    src = CLArray(input)

    counts = zeros(UInt32, 256 * 2)
    for group in 0:1
        for i in 2group:min(length(input), 2group + 2) - 1
            digit = input[i + 1] & 0xff
            counts[Int(digit) * 2 + group + 1] += 1
        end
    end
    offsets = CLArray(vcat(UInt32(0), cumsum(counts)[1:end-1]))

    for _ in 1:10
        dest = similar(src)
        scatter_partial_workgroup!(backend, 2)(dest, src, offsets; ndrange=4)
        KernelAbstractions.synchronize(backend)
        @test Array(dest) == sort(input)
    end
end

const SCAN_LOG_NUM_BANKS = 5
@inline scan_conflict_free_offset(n) = n >> SCAN_LOG_NUM_BANKS

@kernel cpu=false inbounds=true unsafe_indices=true function scan_blocks!(
    op, values, init, neutral, inclusive, flags, prefixes,
)
    len = length(values)
    @uniform block_size = @groupsize()[1]
    temp = @localmem eltype(values) (
        2block_size + scan_conflict_free_offset(2block_size),
    )

    group = @index(Group, Linear) - 1
    lane = @index(Local, Linear) - 1
    groups = @ndrange()[1] ÷ block_size
    block_offset = group * block_size * 2
    ai = lane
    bi = lane + block_size
    bank_offset_a = scan_conflict_free_offset(ai)
    bank_offset_b = scan_conflict_free_offset(bi)

    temp[ai + bank_offset_a + 1] =
        block_offset + ai < len ? values[block_offset + ai + 1] : neutral
    temp[bi + bank_offset_b + 1] =
        block_offset + bi < len ? values[block_offset + bi + 1] : neutral

    offset = typeof(lane)(1)
    next_pow2 = 2block_size
    d = next_pow2 >> 1
    while d > 0
        @synchronize()
        if lane < d
            a = offset * (2lane + 1) - 1
            b = offset * (2lane + 2) - 1
            a += scan_conflict_free_offset(a)
            b += scan_conflict_free_offset(b)
            temp[b + 1] = op(temp[b + 1], temp[a + 1])
        end
        offset <<= 1
        d >>= 1
    end

    if lane == 0
        root = next_pow2 - 1
        temp[root + scan_conflict_free_offset(root) + 1] = group == 0 ? init : neutral
    end

    d = typeof(lane)(1)
    while d < next_pow2
        offset >>= 1
        @synchronize()
        if lane < d
            a = offset * (2lane + 1) - 1
            b = offset * (2lane + 2) - 1
            a += scan_conflict_free_offset(a)
            b += scan_conflict_free_offset(b)
            t = temp[a + 1]
            temp[a + 1] = temp[b + 1]
            temp[b + 1] = op(temp[b + 1], t)
        end
        d <<= 1
    end

    if inclusive || (group != 0 && !isnothing(flags))
        @synchronize()
        first_value = temp[ai + bank_offset_a + 1]
        second_value = temp[bi + bank_offset_b + 1]
        @synchronize()

        if ai > 0
            temp[ai - 1 + scan_conflict_free_offset(ai - 1) + 1] = first_value
        end
        temp[bi - 1 + scan_conflict_free_offset(bi - 1) + 1] = second_value
        if bi == 2block_size - 1
            if group < groups - 1
                temp[bi + bank_offset_b + 1] =
                    op(second_value, values[(group + 1) * block_size * 2])
            else
                temp[bi + bank_offset_b + 1] = op(second_value, values[len])
            end
        end
    end

    @synchronize()

    if bi == 2block_size - 1 && !isnothing(prefixes)
        if isnothing(flags) && !inclusive
            last_global = block_offset + bi
            prefixes[group + 1] = last_global < len ?
                op(temp[bi + bank_offset_b + 1], values[last_global + 1]) :
                temp[bi + bank_offset_b + 1]
        else
            prefixes[group + 1] = temp[bi + bank_offset_b + 1]
        end
    end

    if block_offset + ai < len
        values[block_offset + ai + 1] = temp[ai + bank_offset_a + 1]
    end
    if block_offset + bi < len
        values[block_offset + bi + 1] = temp[bi + bank_offset_b + 1]
    end
end

@testset "local memory loads across barriers" begin
    backend = OpenCLBackend()
    input = UInt32.(1:128)
    values = CLArray(input)
    prefixes = similar(values, 1)

    # Both launches are needed to exercise context handling across barriers.
    kernel = scan_blocks!(backend, 64)
    kernel(+, values, UInt32(0), UInt32(0), false, nothing, prefixes; ndrange=64)
    KernelAbstractions.synchronize(backend)
    kernel(+, prefixes, UInt32(0), UInt32(0), true, nothing, nothing; ndrange=64)
    KernelAbstractions.synchronize(backend)

    @test Array(values) == vcat(UInt32(0), cumsum(input)[1:end-1])
    @test only(Array(prefixes)) == sum(input)
end

function union_localmem(out)
    i = get_local_id(1)
    tmp = CLLocalArray(Union{Missing, Int32}, (64,))
    @inbounds tmp[i] = isodd(i) ? missing : Int32(i)
    work_group_barrier(OpenCL.LOCAL_MEM_FENCE)
    @inbounds x = tmp[65 - i]
    @inbounds out[i] = x === missing ? Int32(-1) : x
    return
end

@testset "bits-union local memory" begin
    out = CLArray{Int32}(undef, 64)
    @opencl local_size=64 global_size=64 union_localmem(out)
    @test Array(out) == [isodd(j) ? Int32(-1) : Int32(j) for j in 64:-1:1]
end

@testset "broadcasting" begin
    a = rand(Float32, 2, 3)
    b = rand(Float32, 2)

    c = a .+ b
    a_cl, b_cl = CLArray(a), CLArray(b)
    c_cl = a_cl .+ b_cl
    @test Array(c_cl) == c
    @test c_cl isa CLArray{Float32, 2, OpenCL.memory_type()}

    if cl.usm_supported(cl.device())
        a_cl, b_cl = CLMatrix{Float32, cl.UnifiedSharedMemory}(a), CLVector{Float32, OpenCL.memory_type()}(b)
        c_cl = a_cl .+ b_cl
        @test Array(c_cl) == c
        @test c_cl isa CLArray{Float32, 2, cl.UnifiedSharedMemory}
    end
end

@testset "correctly rounded Float32 division and sqrt" begin
    if cl.single_fp_config(cl.device()).correctly_rounded_divide_sqrt
        a = rand(Float32, 4096) .+ 0.5f0
        b = rand(Float32, 4096) .+ 0.5f0
        a_cl, b_cl = CLArray(a), CLArray(b)
        @test all(isone, Array(a_cl ./ a_cl))
        @test Array(a_cl ./ b_cl) == a ./ b
        @test Array(sqrt.(a_cl)) == sqrt.(a)
    end
end

@testset "backends" begin
    llvm_backend_llvm = sprint() do io
        OpenCL.code_llvm(io, () -> nothing, (); dump_module = true, backend = :llvm)
    end
    if Int === Int64
        @test occursin("target triple = \"spirv64v1.4-unknown-unknown-unknown\"", llvm_backend_llvm)
    end

    llvm_backend_khronos = sprint() do io
        OpenCL.code_llvm(io, () -> nothing, (); dump_module = true, backend = :khronos)
    end
    if Int === Int64
        @test occursin("target triple = \"spir64-unknown-unknown\"", llvm_backend_khronos)
    end
end

@testset "has_feature folding" begin
    # has_feature must fold at compile time: the feature-bitset global gets baked in and DCE'd,
    # leaving only the branch matching the device.
    function feature_select(a)
        @inbounds a[] = has_feature(:subgroups) ? Int32(12345) : Int32(54321)
        return
    end
    ir = sprint(io -> OpenCL.code_llvm(io, feature_select,
                                       Tuple{CLDeviceArray{Int32, 0, AS.CrossWorkgroup}};
                                       kernel = true))
    @test !occursin("__opencl_feature_bitset", ir)
    if OpenCL.feature_supported(cl.device(), :subgroups)
        @test occursin("12345", ir) && !occursin("54321", ir)
    else
        @test occursin("54321", ir) && !occursin("12345", ir)
    end
end

@testset "concrete evaluation" begin
    # comparing against an irrational converts it with a BigFloat-based method that has to
    # be evaluated at compile time; this regressed when the exception runtime's checked
    # conversions formed an inference cycle with the throw overlays
    function compare_pi(res, x)
        @inbounds res[1] = x[1] < π
        return
    end
    res = CLArray(zeros(Bool, 1))
    @opencl compare_pi(res, CLArray(Float32[3]))
    @test Array(res)[1]
end

@testset "shared method table" begin
    mod = @eval module $(gensym())
        on_device() = Int32(0)
        Base.Experimental.@overlay $(OpenCL.GPUCompiler.SHARED_METHOD_TABLE) on_device() = Int32(1)
        function kernel(a)
            @inbounds a[1] = on_device()
            return
        end
    end

    a = CLArray(Int32[0])
    Base.invokelatest() do
        @opencl mod.kernel(a)
    end
    @test Array(a)[1] == 1
end

# a kernel that reaches an overlay shadowed by another one is dropped from a package image
# when it is loaded (see `Bool` in device/quirks.jl). Julia records the methods of a table
# that shadow a method as its `interferences`.
if hasfield(Method, :interferences)
    @testset "overlays do not shadow one another" begin
        for table in (OpenCL.method_table, OpenCL.SPIRVIntrinsics.method_table)
            shadowed = filter(Base.MethodList(table).ms) do m
                I = m.interferences
                any(i -> isassigned(I, i), eachindex(I))
            end
            @test isempty(shadowed)
        end
    end
end

# failures of the precompile workload don't fail precompilation, so check its kernel here
# (`Pkg.test` runs with `--check-bounds=yes`, which once broke it)
@testset "precompile workload" begin
    @test !isempty(OpenCL.compile_to_obj(OpenCL.precompile_job()).obj)
end

@testset "compilation cache" begin
    mod = @eval module $(gensym())
        @noinline child() = return
        kernel() = child()
    end

    count() = OpenCL.compilations[]
    launch() = @opencl mod.kernel()

    # the initial launch compiles
    n = count()
    Base.invokelatest(launch)
    @test count() == n+1

    # a second launch hits the cache
    Base.invokelatest(launch)
    @test count() == n+1

    # jobs differing only in codegen-level settings get their own artifacts...
    OpenCL.clfunction(mod.kernel, Tuple{}; name="custom")
    @test count() == n+2
    # ... which are cached as well
    OpenCL.clfunction(mod.kernel, Tuple{}; name="custom")
    @test count() == n+2

    # reflection observes already-compiled kernels (by forcing recompilation,
    # which must leave the cached entry in a usable state)
    @test !isempty(sprint(io->(@device_code_llvm io=io Base.invokelatest(launch))))
    n = count()
    Base.invokelatest(launch)
    @test count() == n

    # redefining the kernel recompiles...
    @eval mod kernel() = (child(); child())
    Base.invokelatest(launch)
    @test count() == n+1
    # ... as does redefining a callee
    @eval mod @noinline child() = nothing
    Base.invokelatest(launch)
    @test count() == n+2
end

@testset "device-side reinterpret to a stronger alignment" begin
    function kernel(y, a, offset)
        ptr = reinterpret(Core.LLVMPtr{Int32,AS.CrossWorkgroup}, pointer(a)) + offset
        x = CLDeviceArray{Int32,1,AS.CrossWorkgroup}((2,), ptr)
        b = reinterpret(Int64, x)
        @inbounds y[1] = b[1]
        return
    end
    a = CLArray([1, 2])
    y = OpenCL.zeros(Int, 1)
    @opencl kernel(y, a, 8)
    @test Array(y)[] == 2
    @opencl kernel(y, a, 4)
    @test_throws OpenCL.KernelException cl.finish(cl.queue())
end

struct ScratchArrays
    a::MVector{4,Float32}
    b::MVector{4,Float32}
    c::MVector{4,Float32}
end
@noinline scratch_sum(s::ScratchArrays, i::Int) = @inbounds s.a[i] + s.b[i] + s.c[i]
@noinline scratch_array(x::Float32) = MVector{4,Float32}(x, x + 1f0, x + 2f0, x + 3f0)
@noinline scratch_first(v::MVector{4,Float32}) = @inbounds v[1]

@testset "objects in thread memory" begin
    n = 256
    src = CLArray(Float32.(1:n))
    dst = OpenCL.zeros(Float32, n)

    # objects that survive optimization used to need a device `malloc`, which OpenCL lacks
    function aggregate!(dst, src)
        i = get_global_id()
        x = @inbounds src[i]
        s = ScratchArrays(scratch_array(x), scratch_array(2x), scratch_array(3x))
        @inbounds dst[i] = scratch_sum(s, (i - 1) % 4 + 1)
        return
    end
    @opencl global_size=n aggregate!(dst, src)
    @test Array(dst) == Float32[6i + 3((i - 1) % 4) for i in 1:n]

    # returned from a function, both live at once, and selected at run time
    function select!(dst, src)
        i = get_global_id()
        x = @inbounds src[i]
        a = scratch_array(x)
        b = scratch_array(1000x)
        t = (a, b)
        @inbounds t[i % 2 + 1][1] = 0f0
        @inbounds dst[i] = a[1] + b[1]
        return
    end
    @opencl global_size=n select!(dst, src)
    @test Array(dst) == Float32[isodd(i) ? i : 1000i for i in 1:n]

    # a fresh object per loop iteration reuses its storage
    function loop!(dst, src)
        i = get_global_id()
        x = @inbounds src[i]
        acc = 0f0
        for k in 1:100
            acc += scratch_first(scratch_array(x + k))
        end
        @inbounds dst[i] = acc
        return
    end
    @opencl global_size=n loop!(dst, src)
    @test Array(dst) == Float32[sum(i + k for k in 1:100) for i in 1:n]

    # the previous iteration's object is still live when the next one is allocated
    function carried!(dst, src)
        i = get_global_id()
        v = scratch_array(@inbounds src[i])
        for k in 1:i
            w = scratch_array(Float32(k))
            @inbounds w[1] += v[1]
            v = w
        end
        @inbounds dst[i] = v[1]
        return
    end
    @test_throws "may outlive the loop iteration" @opencl launch=false carried!(dst, src)
end
