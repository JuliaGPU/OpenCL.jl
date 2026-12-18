# Math Functions

using Base: @assume_effects

# TODO: vector types
const generic_types = [Float16, Float32, Float64]


# constants

# without consistent overlays (Julia 1.10), the overlays on Base's throw paths prevent the
# BigFloat-based conversion from being evaluated at compile time.
@static if !HAS_CONSISTENT_OVERLAY
for T in generic_types, R in (RoundUp, RoundDown), irr in (π, ℯ)
    @eval @device_override $T(::typeof($irr), ::typeof($R)) = $@eval($T($irr,$R))
end
end


# generically typed

for gentype in generic_types
@eval begin

@device_override Base.acos(x::$gentype) = @builtin_ccall("acos", $gentype, ($gentype,), x)
@device_override Base.acosh(x::$gentype) = @builtin_ccall("acosh", $gentype, ($gentype,), x)
@device_function acospi(x::$gentype) = @builtin_ccall("acospi", $gentype, ($gentype,), x)

@device_override Base.asin(x::$gentype) = @builtin_ccall("asin", $gentype, ($gentype,), x)
@device_override Base.asinh(x::$gentype) = @builtin_ccall("asinh", $gentype, ($gentype,), x)
@device_function asinpi(x::$gentype) = @builtin_ccall("asinpi", $gentype, ($gentype,), x)

@device_override Base.atan(y_over_x::$gentype) = @builtin_ccall("atan", $gentype, ($gentype,), y_over_x)
@device_override Base.atan(y::$gentype, x::$gentype) = @builtin_ccall("atan2", $gentype, ($gentype, $gentype), y, x)
@device_override Base.atanh(x::$gentype) = @builtin_ccall("atanh", $gentype, ($gentype,), x)
@device_function atanpi(x::$gentype) = @builtin_ccall("atanpi", $gentype, ($gentype,), x)
@device_function atanpi(y::$gentype, x::$gentype) = @builtin_ccall("atan2pi", $gentype, ($gentype, $gentype), y, x)

@device_override Base.cbrt(x::$gentype) = @builtin_ccall("cbrt", $gentype, ($gentype,), x)

@device_override Base.ceil(x::$gentype) = @builtin_ccall("ceil", $gentype, ($gentype,), x)

@device_override Base.copysign(x::$gentype, y::$gentype) = @builtin_ccall("copysign", $gentype, ($gentype, $gentype), x, y)

@device_override Base.cos(x::$gentype) = @builtin_ccall("cos", $gentype, ($gentype,), x)
@device_override Base.cosh(x::$gentype) = @builtin_ccall("cosh", $gentype, ($gentype,), x)
@device_override Base.cospi(x::$gentype) = @builtin_ccall("cospi", $gentype, ($gentype,), x)

@device_override Base.exp(x::$gentype) = @builtin_ccall("exp", $gentype, ($gentype,), x)
@device_override Base.exp2(x::$gentype) = @builtin_ccall("exp2", $gentype, ($gentype,), x)
@device_override Base.exp10(x::$gentype) = @builtin_ccall("exp10", $gentype, ($gentype,), x)
@device_override Base.expm1(x::$gentype) = @builtin_ccall("expm1", $gentype, ($gentype,), x)

@device_override Base.abs(x::$gentype) = @builtin_ccall("fabs", $gentype, ($gentype,), x)

@device_function dim(x::$gentype, y::$gentype) = @builtin_ccall("fdim", $gentype, ($gentype, $gentype), x, y)

@device_override Base.floor(x::$gentype) = @builtin_ccall("floor", $gentype, ($gentype,), x)

@device_override Base.fma(a::$gentype, b::$gentype, c::$gentype) = @builtin_ccall("fma", $gentype, ($gentype, $gentype, $gentype), a, b, c)

# `min` and `max` propagate NaNs and order -0.0 before +0.0, unlike OpenCL's `fmin` and
# `fmax`; Base's versions use `llvm.minimum` and `llvm.maximum`, which GPUCompiler lowers

# NOTE: Julia's mod behaves differently than fmod
#@device_override Base.mod(x::$gentype, y::$gentype) = @builtin_ccall("fmod", $gentype, ($gentype, $gentype), x, y)
# fract(x::$gentype, $gentype *iptr) = @builtin_ccall("fract", $gentype, ($gentype, $gentype *), x, iptr)

@device_override Base.hypot(x::$gentype, y::$gentype) = @builtin_ccall("hypot", $gentype, ($gentype, $gentype), x, y)

@device_override Base.log(x::$gentype) = @builtin_ccall("log", $gentype, ($gentype,), x)
@device_override Base.log2(x::$gentype) = @builtin_ccall("log2", $gentype, ($gentype,), x)
@device_override Base.log10(x::$gentype) = @builtin_ccall("log10", $gentype, ($gentype,), x)
@device_override Base.log1p(x::$gentype) = @builtin_ccall("log1p", $gentype, ($gentype,), x)
@device_function logb(x::$gentype) = @builtin_ccall("logb", $gentype, ($gentype,), x)

@device_function mad(a::$gentype, b::$gentype, c::$gentype) = @builtin_ccall("mad", $gentype, ($gentype, $gentype, $gentype), a, b, c)

@device_function maxmag(x::$gentype, y::$gentype) = @builtin_ccall("maxmag", $gentype, ($gentype, $gentype), x, y)
@device_function minmag(x::$gentype, y::$gentype) = @builtin_ccall("minmag", $gentype, ($gentype, $gentype), x, y)

# modf(x::$gentype, $gentype *iptr) = @builtin_ccall("modf", $gentype, ($gentype, $gentype *), x, iptr)

@device_function nextafter(x::$gentype, y::$gentype) = @builtin_ccall("nextafter", $gentype, ($gentype, $gentype), x, y)

@device_override Base.:(^)(x::$gentype, y::$gentype) = @builtin_ccall("pow", $gentype, ($gentype, $gentype), x, y)
@device_function powr(x::$gentype, y::$gentype) = @builtin_ccall("powr", $gentype, ($gentype, $gentype), x, y)

@device_function rint(x::$gentype) = @builtin_ccall("rint", $gentype, ($gentype,), x)

# `round` rounds ties to even, unlike OpenCL's `round`; Base's version uses `llvm.rint`

@device_function rsqrt(x::$gentype) = @builtin_ccall("rsqrt", $gentype, ($gentype,), x)

@device_override Base.sin(x::$gentype) = @builtin_ccall("sin", $gentype, ($gentype,), x)
@device_override function Base.sincos(x::$gentype)
    cosval = Ref{$gentype}()
    sinval = GC.@preserve cosval begin
        ptr = Base.unsafe_convert(Ptr{$gentype}, cosval)
        llvm_ptr = reinterpret(LLVMPtr{$gentype, AS.Function}, ptr)
        @builtin_ccall("sincos", $gentype, ($gentype, LLVMPtr{$gentype, AS.Function}), x, llvm_ptr)
    end
    return sinval, cosval[]
end
@device_override Base.sinh(x::$gentype) = @builtin_ccall("sinh", $gentype, ($gentype,), x)
@device_override Base.sinpi(x::$gentype) = @builtin_ccall("sinpi", $gentype, ($gentype,), x)

@device_override Base.sqrt(x::$gentype) = @builtin_ccall("sqrt", $gentype, ($gentype,), x)

@device_override Base.tan(x::$gentype) = @builtin_ccall("tan", $gentype, ($gentype,), x)
@device_override Base.tanh(x::$gentype) = @builtin_ccall("tanh", $gentype, ($gentype,), x)
@device_override Base.tanpi(x::$gentype) = @builtin_ccall("tanpi", $gentype, ($gentype,), x)

@device_override Base.trunc(x::$gentype) = @builtin_ccall("trunc", $gentype, ($gentype,), x)

end
end


# specifically typed

# frexp(x::Float32{n}, Int32{n} *exp) = @builtin_ccall("frexp", Float32{n}, (Float32{n}, Int32{n} *), x, exp)
# frexp(x::Float32, Int32 *exp) = @builtin_ccall("frexp", Float32, (Float32, Int32 *), x, exp)
# frexp(x::Float64{n}, Int32{n} *exp) = @builtin_ccall("frexp", Float64{n}, (Float64{n}, Int32{n} *), x, exp)
# frexp(x::Float64, Int32 *exp) = @builtin_ccall("frexp", Float64, (Float64, Int32 *), x, exp)

@device_function ilogb(x::Float16) = @builtin_ccall("ilogb", Int32, (Float16,), x)
# ilogb(x::Float32{n}) = @builtin_ccall("ilogb", Int32{n}, (Float32{n},), x)
@device_function ilogb(x::Float32) = @builtin_ccall("ilogb", Int32, (Float32,), x)
# ilogb(x::Float64{n}) = @builtin_ccall("ilogb", Int32{n}, (Float64{n},), x)
@device_function ilogb(x::Float64) = @builtin_ccall("ilogb", Int32, (Float64,), x)

@device_override Base.ldexp(x::Float16, k::Int32) = @builtin_ccall("ldexp", Float16, (Float16, Int32), x, k)
# ldexp(x::Float32{n}, k::Int32{n}) = @builtin_ccall("ldexp", Float32{n}, (Float32{n}, Int32{n}), x, k)
# ldexp(x::Float32{n}, k::Int32) = @builtin_ccall("ldexp", Float32{n}, (Float32{n}, Int32), x, k)
@device_override Base.ldexp(x::Float32, k::Int32) = @builtin_ccall("ldexp", Float32, (Float32, Int32), x, k)
# ldexp(x::Float64{n}, k::Int32{n}) = @builtin_ccall("ldexp", Float64{n}, (Float64{n}, Int32{n}), x, k)
# ldexp(x::Float64{n}, k::Int32) = @builtin_ccall("ldexp", Float64{n}, (Float64{n}, Int32), x, k)
@device_override Base.ldexp(x::Float64, k::Int32) = @builtin_ccall("ldexp", Float64, (Float64, Int32), x, k)

# lgamma_r(x::Float32{n}, Int32{n} *signp) = @builtin_ccall("lgamma_r", Float32{n}, (Float32{n}, Int32{n} *), x, signp)
# lgamma_r(x::Float32, Int32 *signp) = @builtin_ccall("lgamma_r", Float32, (Float32, Int32 *), x, signp)
# lgamma_r(x::Float64{n}, Int32{n} *signp) = @builtin_ccall("lgamma_r", Float64{n}, (Float64{n}, Int32{n} *), x, signp)
# Float64 lgamma_r(x::Float64, Int32 *signp) = @builtin_ccall("lgamma_r", Float64, (Float64, Int32 *), x, signp)

@device_function nan(nancode::UInt16) = @builtin_ccall("nan", Float16, (UInt16,), nancode)
# nan(nancode::uintn) = @builtin_ccall("nan", Float32{n}, (uintn,), nancode)
@device_function nan(nancode::UInt32) = @builtin_ccall("nan", Float32, (UInt32,), nancode)
# nan(nancode::UInt64{n}) = @builtin_ccall("nan", Float64{n}, (UInt64{n},), nancode)
@device_function nan(nancode::UInt64) = @builtin_ccall("nan", Float64, (UInt64,), nancode)

@device_override Base.:(^)(x::Float16, y::Int32) = @builtin_ccall("pown", Float16, (Float16, Int32), x, y)
# pown(x::Float32{n}, y::Int32{n}) = @builtin_ccall("pown", Float32{n}, (Float32{n}, Int32{n}), x, y)
@device_override Base.:(^)(x::Float32, y::Int32) = @builtin_ccall("pown", Float32, (Float32, Int32), x, y)
# pown(x::Float64{n}, y::Int32{n}) = @builtin_ccall("pown", Float64{n}, (Float64{n}, Int32{n}), x, y)
@device_override Base.:(^)(x::Float64, y::Int32) = @builtin_ccall("pown", Float64, (Float64, Int32), x, y)

# Base computes Float32 integer powers by squaring in Float64, which not every device
# supports, and Float16 ones in Float32. Square in the argument's own type instead, with
# compensated arithmetic to keep the result accurate: a literal exponent then unrolls to
# a few multiplications and FMAs instead of a `pow` call. Like Base, exponents outside of
# the range where Base squares use the float `pow`, restoring the sign for odd exponents
# that aren't exactly representable as a float. The override is `:foldable` so that
# literal expressions like `Float32(2)^(-32)` const-fold.
@device_override @assume_effects :foldable @inline function Base.:(^)(x::T, y::Int64) where {T<:Union{Float16,Float32,Float64}}
    y == -2 && return (i = inv(x); i * i)
    y == -1 && return inv(x)
    y == 0  && return one(x)
    y == 1  && return x
    y == 2  && return x * x
    y == 3  && return x * x * x
    # Float32 has the range and precision for any Float16 power
    T === Float16 && return Float16(Float32(x) ^ y)
    -4096 <= y <= 24576 && return compensated_power_by_squaring(x, y)
    z = abs(x) ^ T(y)
    isodd(y) ? copysign(z, x) : z
end

# Based on Base's `pow_body(::Float64, ::Integer)`: every power is carried as an
# unevaluated sum `hi + lo`, with the rounding errors of the products recovered with FMAs.
# Unlike Base, the pairs are renormalized after every product. Without that, the low parts
# grow until the terms this neglects matter in Float32, and the high part can overflow
# while the sum doesn't. With it, results are within 0.5 ulp in measurements, except close
# to `floatmin` where the low parts are subnormal (1.5 ulp).
@inline function compensated_power_by_squaring(x::T, n::Int64) where {T}
    # renormalizing turns -0.0 into 0.0, so square the magnitude and restore the sign last
    negate = signbit(x) & isodd(n)
    ax = abs(x)
    xhi, xlo = ax, zero(T)
    if n < 0
        xhi = inv(ax)
        isfinite(ax) && (xlo = -fma(ax, xhi, -one(T)) * xhi)
        n = -n
    end
    yhi, ylo = one(T), zero(T)
    while n > 1
        isodd(n) && ((yhi, ylo) = mul_pairs(xhi, xlo, yhi, ylo))
        xhi, xlo = mul_pairs(xhi, xlo, xhi, xlo)
        n >>>= 1
    end
    z = fma(xhi, yhi, muladd(yhi, xlo, xhi * ylo))
    # renormalizing an overflowed pair gives a NaN
    z = ifelse(isnan(z) & !isnan(x), T(Inf), z)
    return ifelse(negate, -z, z)
end

@inline function mul_pairs(ahi::T, alo::T, bhi::T, blo::T) where {T}
    hi = ahi * bhi
    lo = fma(ahi, bhi, -hi) + muladd(ahi, blo, bhi * alo)
    s = hi + lo
    return s, lo - (s - hi)
end

# remquo(x::Float32{n}, y::Float32{n}, Int32{n} *quo) = @builtin_ccall("remquo", Float32{n}, (Float32{n}, Float32{n}, Int32{n} *), x, y, quo)
# remquo(x::Float32, y::Float32, Int32 *quo) = @builtin_ccall("remquo", Float32, (Float32, Float32, Int32 *), x::Float32, y, quo)
# remquo(x::Float64{n}, y::Float64{n}, Int32{n} *quo) = @builtin_ccall("remquo", Float64{n}, (Float64{n}, Float64{n}, Int32{n} *), x, y, quo)
# remquo(x::Float64, y::Float64, Int32 *quo) = @builtin_ccall("remquo", Float64, (Float64, Float64, Int32 *), x, y, quo)

@device_function rootn(x::Float16, y::Int32) = @builtin_ccall("rootn", Float16, (Float16, Int32), x, y)
# rootn(x::Float32{n}, y::Int32{n}) = @builtin_ccall("rootn", Float32{n}, (Float32{n}, Int32{n}), x, y)
@device_function rootn(x::Float32, y::Int32) = @builtin_ccall("rootn", Float32, (Float32, Int32), x, y)
# rootn(x::Float64{n}, y::Int32{n}) = @builtin_ccall("rootn", Float64{n}, (Float64{n}, Int32{n}), x, y)
@device_function rootn(x::Float64, y::Int32) = @builtin_ccall("rootn", Float64, (Float64, Int32), x, y)


# native: implementation-defined precision, typically a single hardware instruction.
#
# OpenCL C defines these for `float` only, and drivers differ in which half-precision ones
# they have (Intel's CPU runtime has none, PoCL lacks the trigonometric ones), so the
# `Float16` methods compute in `Float32`. On an Intel Arc B390 that is within 7% of the
# half-precision natives.

for f in (:cos, :exp, :exp2, :exp10, :log, :log2, :log10, :recip, :rsqrt, :sin, :sqrt, :tan)
    nf = Symbol(:native_, f)
    @eval begin
        @device_function $nf(x::Float32) = @builtin_ccall($(String(nf)), Float32, (Float32,), x)
        @device_function $nf(x::Float16) = Float16($nf(Float32(x)))
    end
end
for f in (:divide, :powr)
    nf = Symbol(:native_, f)
    @eval begin
        @device_function $nf(x::Float32, y::Float32) = @builtin_ccall($(String(nf)), Float32, (Float32, Float32), x, y)
        @device_function $nf(x::Float16, y::Float16) = Float16($nf(Float32(x), Float32(y)))
    end
end

# `@fastmath` using the native functions, like CUDA.jl's fast intrinsics.
#
# These are separate tables that a back end adds to its method table stack, as whether the
# native functions pay off depends on the device, and some toolchains can't lower them at all
# (e.g. spirv2clc). They are split by what the measurements so far say:
#
# - `fastmath_trig_overrides`: `sin`, `cos`, `tan` and `sincos`. On PoCL's CPU device these
#   are 20-65% faster than the accurate builtins (`sincos` 4x), with errors of 2-3 ulp, but
#   only for arguments up to about 10^4 in magnitude: the argument reduction is inaccurate
#   beyond that (absolute errors of about 0.03 at 10^6). 2.8-3.5x faster on Intel Xe.
# - `fastmath_explog_overrides`: `exp`, `exp2`, `exp10`, `log`, `log2` and `log10`. On PoCL
#   these are the accurate builtins; they are faster on Intel Xe.
#
# Left out on purpose: `pow_fast` (PoCL's `native_powr` is 3x slower than `pow`), and
# `div_fast` and `inv_fast`, where `native_divide` and `native_recip` are no faster on PoCL
# and, being opaque calls, keep LLVM from folding and vectorizing the division.
#
# Plain (not consistent) overlays: native results differ from what Base's fast variants
# compute.
Base.Experimental.@MethodTable(fastmath_trig_overrides)
Base.Experimental.@MethodTable(fastmath_explog_overrides)

for T in (Float16, Float32)
    for f in (:cos, :sin, :tan)
        @eval Base.Experimental.@overlay fastmath_trig_overrides Base.FastMath.$(Symbol(f, :_fast))(x::$T) = $(Symbol(:native_, f))(x)
    end
    @eval Base.Experimental.@overlay fastmath_trig_overrides Base.FastMath.sincos_fast(x::$T) = (native_sin(x), native_cos(x))
    for f in (:exp, :exp2, :exp10, :log, :log2, :log10)
        @eval Base.Experimental.@overlay fastmath_explog_overrides Base.FastMath.$(Symbol(f, :_fast))(x::$T) = $(Symbol(:native_, f))(x)
    end
end

# half_: Float32 with at least 11 bits of precision (not half arguments)

for f in (:cos, :exp, :exp2, :exp10, :log, :log2, :log10, :recip, :rsqrt, :sin, :sqrt, :tan)
    hf = Symbol(:half_, f)
    @eval @device_function $hf(x::Float32) = @builtin_ccall($(String(hf)), Float32, (Float32,), x)
end
for f in (:divide, :powr)
    hf = Symbol(:half_, f)
    @eval @device_function $hf(x::Float32, y::Float32) = @builtin_ccall($(String(hf)), Float32, (Float32, Float32), x, y)
end

function _mulhi(a::Int64, b::Int64)
    shift = sizeof(a) * 4
    mask = typemax(UInt32)
    a1, a2 = (a >> shift), a & mask
    b1, b2 = (b >> shift), b & mask
    a1b1, a1b2, a2b1 = a1*b1, a1*b2, a2*b1
    t1 = a1b2 + _mulhi(a2 % UInt32, b2 % UInt32)
    t2 = a2b1 + (t1 & mask)
    a1b1 + (t1 >> shift) + (t2 >> shift)
end
@static if isdefined(Base.MultiplicativeInverses, :_mul_high)
    _mulhi(a::T, b::T) where {T<:Union{Signed, Unsigned}} = Base.MultiplicativeInverses._mul_high(a, b)
    @device_override Base.MultiplicativeInverses._mul_high(a::Int64, b::Int64) = _mulhi(a, b)
else
    _mulhi(a::T, b::T) where {T<:Union{Signed, Unsigned}} = ((widen(a)*b) >>> (sizeof(a)*8)) % T
    @device_override function Base.div(a::Int64, b::Base.MultiplicativeInverses.SignedMultiplicativeInverse{Int64})
        x = _mulhi(a, b.multiplier)
        x += (a*b.addmul) % Int64
        ifelse(abs(b.divisor) == 1, a*b.divisor, (signbit(x) + (x >> b.shift)) % Int64)
    end
end
