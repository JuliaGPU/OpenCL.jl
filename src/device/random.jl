## random number generation

using Random
import RandomNumbers

# RNG state lives in work-group-local memory. With subgroups, one (key, counter) slot per subgroup
# indexed by subgroup id; without, one slot per work-item indexed by its linear id in the work-group.
# `has_feature(:subgroups)` folds at compile time, so only one layout is emitted; the host sizes the
# local memory to match (see `enqueue_kernel`).
@inline rng_nslots() =
    has_feature(:subgroups) ? Int(get_num_sub_groups()) :
                              Int(get_local_size(1) * get_local_size(2) * get_local_size(3))
@inline function rng_slot()   # 1-based slot index for this work-item
    if has_feature(:subgroups)
        return Int(get_sub_group_id())
    else
        lx = get_local_id(1) - 1; ly = get_local_id(2) - 1; lz = get_local_id(3) - 1
        return lx + get_local_size(1) * (ly + get_local_size(2) * lz) + 1
    end
end
# global linear id from get_global_id/get_global_size (always available), avoiding the OpenCL 2.0
# get_global_linear_id builtin.
@inline function global_linear_id()
    gx = get_global_id(1) - 1; gy = get_global_id(2) - 1; gz = get_global_id(3) - 1
    return gx + get_global_size(1) * (gy + get_global_size(2) * gz) + 1
end

# local memory with the actual seed, set by `initialize_rng_state` or overridden by `seed!`
@device_function @inline function global_random_keys()
    ptr = random_keys()::LLVMPtr{UInt32, AS.Workgroup}
    return CLDeviceArray{UInt32, 1, AS.Workgroup}((rng_nslots(),), ptr)
end

# local memory with per-slot counters, incremented when generating numbers
@device_function @inline function global_random_counters()
    ptr = random_counters()::LLVMPtr{UInt32, AS.Workgroup}
    return CLDeviceArray{UInt32, 1, AS.Workgroup}((rng_nslots(),), ptr)
end

# initialization function, called automatically at the start of each kernel.
# it must return nothing, as the kernel calls it as a void function.
@device_function function initialize_rng_state()
    slot = rng_slot()
    @inbounds global_random_keys()[slot] = kernel_state().random_seed
    @inbounds global_random_counters()[slot] = 0
    return
end

# generators

using Random123: philox2x_round, philox2x_bumpkey

# GPU-compatible/optimized version of the generator from Random123.jl
struct Philox2x32{R} <: RandomNumbers.AbstractRNG{UInt64} end

# default to 7 rounds; enough to pass SmallCrush
@inline Philox2x32() = Philox2x32{7}()

@inline function Base.getproperty(rng::Philox2x32, field::Symbol)
    if field === :key
        @inbounds global_random_keys()[rng_slot()]
    elseif field === :ctr1
        @inbounds global_random_counters()[rng_slot()]
    elseif field === :ctr2
        unsafe_trunc(UInt32, global_linear_id())
    end
end

@inline function Base.setproperty!(rng::Philox2x32, field::Symbol, x)
    if field === :key
        @inbounds global_random_keys()[rng_slot()] = x
    elseif field === :ctr1
        @inbounds global_random_counters()[rng_slot()] = x
    end
    return rng
end

@device_override @inline Random.default_rng() = Philox2x32()

"""
    Random.seed!(rng::Philox2x32, seed::Integer, [counter::Integer=0])

Seed the on-device Philox2x32 generator with an UInt32 number.
Should be called by at least one thread per warp.
"""
function Random.seed!(rng::Philox2x32, seed::Integer, counter::Integer=UInt32(0))
    rng.key = seed % UInt32
    rng.ctr1 = counter
    return
end

# seeding the implicit default RNG
@static if VERSION >= v"1.11-"
    @device_override Random.seed!(seed) =
        Random.seed!(Random.default_rng(), seed)
else
    @device_override Random.seed!(::Random._GLOBAL_RNG, seed) =
        Random.seed!(Random.default_rng(), seed)
end

@static if VERSION >= v"1.11-"
    # `Random.seed!(::AbstractRNG)` now passes a `nothing` seed value
    # TODO: I don't think there is any way in OpenCL to make this nondeterministic
    Random.seed!(rng::Philox2x32, seed::Nothing) =
        Random.seed!(rng, kernel_state().random_seed)
else
    # ... where it used to call `Random_make_seed()`
    @device_override Random.make_seed() = kernel_state().random_seed
end

"""
    Random.rand(rng::Philox2x32, UInt32)

Generate a byte of random data using the on-device Tausworthe generator.
"""
function Random.rand(rng::Philox2x32{R},::Type{UInt64}) where {R}
    ctr1, ctr2, key = rng.ctr1, rng.ctr2, rng.key

    if R > 0                               ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 1  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 2  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 3  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 4  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 5  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 6  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 7  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 8  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 9  key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 10 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 11 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 12 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 13 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 14 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end
    if R > 15 key = philox2x_bumpkey(key); ctr1, ctr2 = philox2x_round(ctr1, ctr2, key); end

    # update the warp counter
    # NOTE: this performs the same update on every thread in the warp, but each warp writes
    #       to a unique location so the duplicate writes are innocuous
    # XXX: what if this overflows? we can't increment ctr2. bump the key?
    rng.ctr1 += Int32(1)

    # NOTE: it's too expensive to keep both numbers around in case the user only wanted one,
    #       so just make our 2x32 generator return 64-bit numbers by default.
    return (ctr1 % UInt64) << 32 | (ctr2 % UInt64)
end



# normally distributed random numbers using Ziggurat algorithm
#
# copied from Base because we don't support its global tables

# a hacky method of exposing constant tables as constant GPU memory
function emit_constant_array(name::Symbol, data::AbstractArray{T}) where {T}
    generate_llvmcall(ConstantArrayIR(name, data), LLVMPtr{T,AS.UniformConstant}, Tuple{})
end

# the IR generator of `emit_constant_array`: a callable object with abstractly-typed fields
# instead of a closure, so that it is compiled once instead of for every element type
struct ConstantArrayIR
    name::Symbol
    data::AbstractArray
end

function (gen::ConstantArrayIR)(builder)
    (; name, data) = gen
    T = eltype(data)
    T_val = convert(LLVMType, T)
    T_ptr = convert(LLVMType, LLVMPtr{T,AS.UniformConstant})

    # create a global memory global variable
    # TODO: global_var alignment?
    T_global = LLVM.ArrayType(T_val, length(data))
    # every call site links in its own, identical definition of the table under this name.
    # ODR linkage lets the linker keep a single one, where internal definitions would be
    # renamed apart and all kept.
    gv = GlobalVariable(current_module(builder), T_global, "gpu_$(name)_data",
                        AS.UniformConstant)
    gv.linkage = LLVM.Linkage.LinkOnceODR
    gv.initializer = ConstantArray(data)
    gv.alignment = 16

    ptr = gep!(builder, T_global, gv, [ConstantInt(0), ConstantInt(0)])
    bitcast!(builder, ptr, T_ptr)
end

for var in [:ki, :wi, :fi, :ke, :we, :fe]
    val = getfield(Random, var)
    gpu_var = Symbol("gpu_$var")
    arr_typ = :(CLDeviceArray{$(eltype(val)),$(ndims(val)),AS.UniformConstant})
    @eval @inline @generated function $gpu_var()
        ptr = emit_constant_array($(QuoteNode(var)), $val)
        Expr(:call, $arr_typ, $(size(val)), ptr)
    end
end

## randn

@device_override @inline function Random.randn(rng::AbstractRNG)
    @label retry
    r = Random.rand(rng, Random.UInt52Raw())
    @inbounds begin
        r &= 0x000fffffffffffff
        rabs = Int64(r >> 1) # One bit for the sign
        idx = rabs & 0xFF
        x = ifelse(r % Bool, -rabs, rabs)*gpu_wi()[idx+1]
        rabs < gpu_ki()[idx+1] && return x # 99.3% of the time we return here 1st try
        # TODO: This code could be outlined once LLVM supports LDS access in recursively-called functions
        @inbounds if idx == 0
            while true
                xx = -Random.ziggurat_nor_inv_r*log(Random.rand(rng))
                yy = -log(Random.rand(rng))
                yy+yy > xx*xx &&
                    return (rabs >> 8) % Bool ? -Random.ziggurat_nor_r-xx : Random.ziggurat_nor_r+xx
            end
        elseif (gpu_fi()[idx] - gpu_fi()[idx+1])*Random.rand(rng) + gpu_fi()[idx+1] < exp(-0.5*x*x)
            return x # return from the triangular area
        else
            @goto retry
        end
    end
end

# Signature of Random's generic `AbstractFloat` fallbacks. Kept as a constant because
# spelling it inline (e.g. with `@invoke`) constructs the `UnionAll` at run time, which
# inference no longer folds away as of Julia 1.14 (JuliaLang/julia#62001).
const AbstractFloatFallback = Tuple{AbstractRNG, Type{<:AbstractFloat}}

# Use the table-free fallback, but compute it in Float32 because its polar transform can
# overflow in Float16. Keep this scoped to our RNG: overlay methods take precedence over
# regular dispatch and an AbstractRNG method would shadow methods for other device RNGs.
@device_override @inline function Random.randn(rng::Philox2x32, ::Type{T}) where {T <: Union{Float16, Float32}}
    T(invoke(Random.randn, AbstractFloatFallback, rng, Float32))
end

## randexp

@device_override @inline function Random.randexp(rng::AbstractRNG)
    @label retry
    ri = Random.rand(rng, Random.UInt52Raw())
    @inbounds begin
        ri &= 0x000fffffffffffff
        idx = ri & 0xFF
        x = ri*gpu_we()[idx+1]
        ri < gpu_ke()[idx+1] && return x # 98.9% of the time we return here 1st try
        # TODO: This code could be outlined once LLVM supports LDS access in recursively-called functions
        @inbounds if idx == 0
            return Random.ziggurat_exp_r - log(Random.rand(rng))
        elseif (gpu_fe()[idx] - gpu_fe()[idx+1])*Random.rand(rng) + gpu_fe()[idx+1] < exp(-x)
            return x # return from the triangular area
        else
            @goto retry
        end
    end
end

# Compute through Float32 to avoid requiring Float16 `log1p` support.
@device_override @inline function Random.randexp(rng::Philox2x32, ::Type{T}) where {T <: Union{Float16, Float32}}
    T(invoke(Random.randexp, AbstractFloatFallback, rng, Float32))
end

# NOTE: not a consistent overlay (as used by `@device_override`), as this returns a different
#       sampler than the host method: concrete evaluation would otherwise substitute the
#       latter, which our overlaid `rand` methods then fail to handle.
Base.Experimental.@overlay method_table Random.Sampler(::Type{<:AbstractRNG}, r::AbstractUnitRange{T},
                                ::Random.Repetition) where {T<:Union{Int64, UInt64}} = Random.SamplerRangeFast(r)
