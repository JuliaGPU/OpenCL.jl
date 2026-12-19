using SIMD
import GPUCompiler
import SpecialFunctions

function call_on_device(f, args...)
    function kernel(res, f, args...)
        res[] = f(args...)
        return
    end
    T = OpenCL.code_typed(() -> f(args...), ())[][2]
    res = CLArray{T, 0}(undef)
    @opencl kernel(res, f, args...)
    return OpenCL.@allowscalar res[]
end

const float_types = filter(x -> x <: Base.IEEEFloat, GPUArraysTestSuite.supported_eltypes(CLArray))

@testset "barrier" begin

# work-group
@on_device barrier(OpenCL.LOCAL_MEM_FENCE)
@on_device barrier(OpenCL.GLOBAL_MEM_FENCE)
@on_device barrier(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)

@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE)
@on_device work_group_barrier(OpenCL.GLOBAL_MEM_FENCE)
@on_device work_group_barrier(OpenCL.IMAGE_MEM_FENCE)

@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)
@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE | OpenCL.IMAGE_MEM_FENCE)
@on_device work_group_barrier(OpenCL.GLOBAL_MEM_FENCE | OpenCL.LOCAL_MEM_FENCE | OpenCL.IMAGE_MEM_FENCE)

@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_scope_work_item)
@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_scope_work_group)
@on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_scope_device)
cl.memory_backend() isa cl.SVMBackend && @on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_scope_all_svm_devices)
cl.sub_groups_supported(cl.device()) && @on_device work_group_barrier(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_scope_sub_group)

# sub-group (only when the device supports subgroups)
if cl.sub_groups_supported(cl.device())
    @on_device sub_group_barrier(OpenCL.LOCAL_MEM_FENCE)
    @on_device sub_group_barrier(OpenCL.GLOBAL_MEM_FENCE)
    @on_device sub_group_barrier(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)
end
end

@testset "mem_fence" begin

@on_device mem_fence(OpenCL.LOCAL_MEM_FENCE)
@on_device mem_fence(OpenCL.GLOBAL_MEM_FENCE)
@on_device mem_fence(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)

@on_device read_mem_fence(OpenCL.LOCAL_MEM_FENCE)
@on_device read_mem_fence(OpenCL.GLOBAL_MEM_FENCE)
@on_device read_mem_fence(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)

@on_device write_mem_fence(OpenCL.LOCAL_MEM_FENCE)
@on_device write_mem_fence(OpenCL.GLOBAL_MEM_FENCE)
@on_device write_mem_fence(OpenCL.LOCAL_MEM_FENCE | OpenCL.GLOBAL_MEM_FENCE)

end

@testset "atomic_work_item_fence" begin

@on_device atomic_work_item_fence(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_order_relaxed, OpenCL.memory_scope_work_item)
@on_device atomic_work_item_fence(OpenCL.GLOBAL_MEM_FENCE, OpenCL.memory_order_acquire, OpenCL.memory_scope_work_group)
@on_device atomic_work_item_fence(OpenCL.IMAGE_MEM_FENCE, OpenCL.memory_order_release, OpenCL.memory_scope_device)
cl.memory_backend() isa cl.SVMBackend && @on_device atomic_work_item_fence(OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_order_acq_rel, OpenCL.memory_scope_all_svm_devices)
@on_device atomic_work_item_fence(OpenCL.GLOBAL_MEM_FENCE, OpenCL.memory_order_seq_cst, OpenCL.memory_scope_sub_group)
@on_device atomic_work_item_fence(OpenCL.IMAGE_MEM_FENCE | OpenCL.LOCAL_MEM_FENCE, OpenCL.memory_order_acquire, OpenCL.memory_scope_sub_group)

end

@testset "math" begin

@testset "unary - $T" for T in float_types
    @testset "$f" for f in [
            acos, acosh,
            asin, asinh,
            atan, atanh,
            cbrt,
            ceil,
            cos, cosh, cospi,
            exp, exp2, exp10, expm1,
            abs,
            floor,
            log, log2, log10, log1p,
            round,
            sin, sinh, sinpi,
            sqrt,
            tan, tanh, tanpi,
            trunc,
        ]
        x = rand(T)
        if f == acosh
            x += 1
        end
        @test call_on_device(f, x) ≈ f(x)
    end
end

@testset "binary - $T" for T in float_types
    @testset "$f" for f in [
            atan,
            copysign,
            max,
            min,
            hypot,
            (^),
        ]
        x = rand(T)
        y = rand(T)
        @test call_on_device(f, x, y) ≈ f(x, y)
    end
end

# `round` rounds ties to even, unlike OpenCL's `round`
@testset "round ties - $T" for T in float_types
    for x in T[0.5, 1.5, 2.5, -0.5, -2.5]
        @test isequal(call_on_device(round, x), round(x))
    end
end

# `min` and `max` propagate NaNs and order -0.0 before +0.0, unlike OpenCL's `fmin`/`fmax`
@testset "min and max special values - $T" for T in float_types
    for (x, y) in ((T(NaN), one(T)), (one(T), T(NaN)), (-zero(T), zero(T)), (zero(T), -zero(T)))
        @test isequal(call_on_device(min, x, y), min(x, y))
        @test isequal(call_on_device(max, x, y), max(x, y))
    end
end

@testset "ternary - $T" for T in float_types
    @testset "$f" for f in [
            fma,
        ]
        x = rand(T)
        y = rand(T)
        z = rand(T)
        @test call_on_device(f, x, y, z) ≈ f(x, y, z)
    end
end

@testset "SpecialFunctions - $T" for T in float_types
    @testset "$f" for f in [
            SpecialFunctions.erf, SpecialFunctions.erfc,
            SpecialFunctions.gamma, SpecialFunctions.loggamma,
        ]
        # keep the gamma functions away from their zeros and poles
        x = f in (SpecialFunctions.gamma, SpecialFunctions.loggamma) ? rand(T) + T(2.5) : rand(T)
        @test call_on_device(f, x) ≈ f(x)
    end
end

# SpecialFunctions' BigFloat `erfcx` evaluates exp(x²)·erfc(x) for x ≤ 2^15 when `long` is
# 32 bits (Windows), which exceeds MPFR's exponent range and yields NaN for x ≳ 27300. For
# x > 2^14 this uses the asymptotic series (DLMF 7.12.1) instead; its terms shrink by a
# factor of at least 2^28 there, and the error is below the first omitted term.
# SpecialFunctions#584 fixes this upstream; drop this once a release with it is required.
function erfcx_reference(x::BigFloat)
    (isfinite(x) && x > 0x1p14) || return SpecialFunctions.erfcx(x)
    v = 1 / (2 * x * x)
    s = w = one(x)
    k = 1
    while abs(w) > eps(BigFloat) / 4
        w *= -k * v
        s += w
        k += 2
    end
    return s / (x * sqrt(BigFloat(π)))
end

# `erfcx` is implemented in Julia rather than by an OpenCL builtin, so check it against a
# 256-bit reference across the whole range, including overflow for negative arguments.
@testset "SpecialFunctions.erfcx - $T" for T in float_types
    mags = filter(isfinite, T.(exp2.(range(log2(floatmin(T)), log2(floatmax(T)); length=500))))
    lin = T.(range(0, 30; length=301))
    xs = [mags; -mags; lin; -lin; T(Inf); -T(Inf); T(NaN)]
    ys = Array(SpecialFunctions.erfcx.(CLArray(xs)))
    refs = setprecision(() -> T.(erfcx_reference.(big.(xs))), BigFloat, 256)
    # the bound allows for the device's `expm1`, which OpenCL requires to be within 3 ulp
    agrees(y, r) = isequal(y, r) || (isfinite(r) && abs(big(y) - big(r)) <= 4 * eps(r))
    @test isempty(xs[.!agrees.(ys, refs)])
end

# Regression test for #428: `^(::Float, ::Int64)` must not truncate the
# exponent through Int32, since `y % Int32` wraps for |y| ≥ 2^31 and would
# flip the sign of the exponent (producing 0 instead of Inf, etc.).
# The reference is computed in Float64: Julia 1.13's Float16/Float32 `^(x, ::Integer)`
# drops the sign for large odd exponents (JuliaLang/julia#62527).
@testset "^(::$T, ::Int64) with out-of-Int32 exponent" for T in float_types
    y = Int64(typemax(Int32)) + Int64(1)  # smallest Int64 not representable as Int32
    pow(x, n) = T(Float64(x) ^ n)
    for x in (T(1.5), T(0.5), T(-1))
        @test call_on_device(^, x, y) === pow(x, y)
        @test call_on_device(^, x, -y) === pow(x, -y)
        @test call_on_device(^, x, y + 1) === pow(x, y + 1)
    end
end

# Integer exponents in Base's power-by-squaring range are computed by compensated power by
# squaring instead of with the `pow` builtin. Check the accuracy against a BigFloat
# reference, for inputs whose powers cover the normal range, and that a literal exponent
# computes the same value as a runtime one.
@testset "^(::$T, ::Int64) accuracy" for T in float_types
    ulps(r, x, n) = (ref = big(x)^n; Float64(abs(big(r) - ref) / eps(T(ref))))
    for n in (4, 5, 7, 16, 33, 255, 1024, 4096, 24576, -3, -4, -17, -1024, -4096)
        lo, hi = minmax(log2(floatmin(T)) / n, log2(floatmax(T)) / n)
        xs = [T(exp2(lo + (hi - lo) * (i + 0.5) / 10_000)) * (isodd(i) ? -1 : 1) for i in 0:9_999]
        filter!(x -> floatmin(T) <= abs(T(big(x)^n)) <= floatmax(T), xs)
        res = Array(map(x -> x^n, CLArray(xs)))
        @test maximum(ulps.(res, xs, n)) <= (T == Float16 ? 1 : 2)
    end

    xs = rand(T, 1024) .* 4 .- 2
    # Float16 powers in Float32 used to give a different result for this one
    T == Float16 && push!(xs, reinterpret(Float16, 0x1c0a))
    xs = CLArray(xs)
    for (n, f) in ((-2, x -> x^-2), (3, x -> x^3), (4, x -> x^4), (5, x -> x^5),
                   (-4, x -> x^-4), (17, x -> x^17))
        @test Array(map(f, xs)) == Array(map(x -> x^n, xs))
    end
end

@testset "^(::$T, ::Int64) special values" for T in float_types
    xs = T[0, -0.0, 1, -1, 2, -2, 0.5, -0.5, Inf, -Inf, NaN, floatmax(T), -floatmin(T)]
    for n in (4, 5, -4, -5, 100, 101, -100, -101)
        @test isequal(Array(map(x -> x^n, CLArray(xs))), T.(big.(xs) .^ n))
    end
end

# powers just below `floatmax`, which overflowed with an unnormalized high part
@testset "^(::$T, ::Int64) close to overflow" for T in float_types
    T == Float16 && continue
    cases = T == Float32 ? ((0.91700405f0, -1024), (reinterpret(Float32, 0x44cb2ff5), 12)) :
                           ((2.00271474561164, 1022),)
    for (x, n) in cases
        @test Array(map(x -> x^n, CLArray([x])))[1] === T(big(x)^n)
    end
end

literal_exponent_kernel(a) = (@inbounds a[1] = a[1]^4 + a[2]^-5; return)
@testset "^(::$T, ::Int64) with a literal exponent doesn't call pow" for T in float_types
    ir = sprint(io -> @device_code_llvm io=io @opencl launch=false literal_exponent_kernel(CLArray(T[2, 3])))
    @test !occursin(r"call .*(@_Z\d+pow|@llvm\.pow)", ir)
end

@testset "OpenCL-specific unary - $T" for T in float_types
    @testset "$f" for f in [
            OpenCL.acospi,
            OpenCL.asinpi,
            OpenCL.atanpi,
            OpenCL.logb,
            OpenCL.rint,
            OpenCL.rsqrt,
        ]
        x = rand(T)
        @test call_on_device(f, x) isa Real  # Just check it doesn't error
    end
    @test call_on_device(OpenCL.ilogb, T(8.0)) isa Int32
    @test call_on_device(OpenCL.nan, Base.uinttype(T)(0)) isa T
end

@testset "OpenCL-specific binary - $T" for T in float_types
    @testset "$f" for f in [
            OpenCL.atanpi,
            OpenCL.dim,
            OpenCL.maxmag,
            OpenCL.minmag,
            OpenCL.nextafter,
            OpenCL.powr,
        ]
        x = rand(T)
        y = rand(T)
        @test call_on_device(f, x, y) isa Real  # Just check it doesn't error
    end
    @test call_on_device(OpenCL.rootn, T(8.0), Int32(3)) ≈ T(2.0)
end

@testset "OpenCL-specific ternary - $T" for T in float_types
    x = rand(T)
    y = rand(T)
    z = rand(T)
    @test call_on_device(OpenCL.mad, x, y, z) ≈ x * y + z
end

# native precision is implementation-defined: only check that the result is close.
# the half-precision methods compute in single precision, so they work on every device.
@testset "native - $T" for T in filter(T -> T in (Float16, Float32), float_types)
    x = T(0.5) + rand(T)
    y = T(0.5) + rand(T)
    rtol = T == Float16 ? 1.0e-2 : 1.0e-3
    @testset "$f" for (f, ref) in [
            OpenCL.native_cos => cos, OpenCL.native_sin => sin, OpenCL.native_tan => tan,
            OpenCL.native_exp => exp, OpenCL.native_exp2 => exp2, OpenCL.native_exp10 => exp10,
            OpenCL.native_log => log, OpenCL.native_log2 => log2, OpenCL.native_log10 => log10,
            OpenCL.native_recip => inv, OpenCL.native_rsqrt => x -> 1 / sqrt(x),
            OpenCL.native_sqrt => sqrt,
        ]
        # keep log away from its root, where a relative tolerance is meaningless
        xi = ref in (log, log2, log10) ? x + one(T) : x
        @test call_on_device(f, xi) ≈ ref(xi) rtol = rtol
    end
    @test call_on_device(OpenCL.native_divide, x, y) ≈ x / y rtol = rtol
    @test call_on_device(OpenCL.native_powr, x, y) ≈ x^y rtol = rtol
end

function fastmath_trig_kernel(S, C, T, SC, X)
    i = get_global_id()
    @inbounds begin
        x = X[i]
        S[i] = @fastmath sin(x)
        C[i] = @fastmath cos(x)
        T[i] = @fastmath tan(x)
        s, c = @fastmath sincos(x)
        SC[i] = s - c
    end
    return
end
function fastmath_explog_kernel(E, L, X)
    i = get_global_id()
    @inbounds begin
        x = X[i]
        E[i] = @fastmath exp(x) + exp2(x) + exp10(x)
        L[i] = @fastmath log(x) + log2(x) + log10(x)
    end
    return
end
fastmath_div_kernel(a, b) = (@inbounds a[1] = @fastmath inv(b[1]) + b[1] / b[2] + b[1]^b[2]; return)

@testset "@fastmath - $FT" for FT in float_types
    # single and half precision use the native functions
    native = FT != Float64
    uses(f, ir) = occursin("native_$f", ir)

    # the accuracy of the native functions is implementation-defined. PoCL's trigonometric
    # ones are within a few ulp, but only for arguments up to about 10^4 in magnitude
    pocl = occursin("pocl", lowercase(cl.platform().vendor))
    specials = FT[0, -0.0, floatmin(FT)]
    xs = pocl ? FT[specials; 1.0e-3; 1.0e3; range(-100, 100; length = 1000)] :
                FT[specials; 1.0e-3; range(-π, π; length = 1000)]
    X = CLArray(xs)
    S, C, T, SC = (similar(X) for _ in 1:4)
    ir = sprint() do io
        @device_code_llvm io=io debuginfo=:none dump_module=true @opencl global_size=length(X) fastmath_trig_kernel(S, C, T, SC, X)
    end

    # on PoCL, within a few ulp of the exact results, or (near zeros) a few ulp of one
    within(Y, f) = all(zip(Array(Y), xs)) do (y, x)
        ref = f(big(x))
        err = abs(y - ref)
        pocl ? (err <= 4 * eps(FT(ref)) || err <= 4 * eps(FT)) : err <= max(1, abs(ref)) / 2^10
    end
    @test within(S, sin)
    @test within(C, cos)
    @test within(T, tan)
    @test within(SC, x -> sin(x) - cos(x))
    pocl && @test isequal(Array(S)[1:3], specials)

    @test uses("sin", ir) == native
    @test uses("cos", ir) == native
    @test uses("tan", ir) == native
    @test occursin("_Z6sincos", ir) == !native

    xs = FT[0.25; 0.5; range(1, 4; length = 100)]
    X = CLArray(xs)
    E, L = similar(X), similar(X)
    ir = sprint() do io
        @device_code_llvm io=io debuginfo=:none dump_module=true @opencl global_size=length(X) fastmath_explog_kernel(E, L, X)
    end
    rtol = FT == Float16 ? 1.0e-2 : 1.0e-3
    @test Array(E) ≈ exp.(xs) .+ exp2.(xs) .+ exp10.(xs) rtol = rtol
    @test Array(L) ≈ log.(xs) .+ log2.(xs) .+ log10.(xs) rtol = rtol atol = rtol
    @testset "$f" for f in ("exp", "exp2", "exp10", "log", "log2", "log10")
        @test occursin(Regex("native_$f[^0-9]"), ir) == native
    end

    # division, inversion and powers don't use the native functions
    a = CLArray(zeros(FT, 1))
    b = CLArray(FT[0.5, 3])
    ir = sprint() do io
        @device_code_llvm io=io debuginfo=:none dump_module=true @opencl fastmath_div_kernel(a, b)
    end
    @test !occursin("native_", ir)
    @test Array(a)[1] ≈ inv(FT(0.5)) + FT(0.5) / FT(3) + FT(0.5)^FT(3) rtol = rtol
end

# half_ allows up to 8192 ulp, ≈ 2^-10 relative error
@testset "half_" begin
    x = 0.5f0 + rand(Float32)
    y = 0.5f0 + rand(Float32)
    @testset "$f" for (f, ref) in [
            OpenCL.half_cos => cos, OpenCL.half_sin => sin, OpenCL.half_tan => tan,
            OpenCL.half_exp => exp, OpenCL.half_exp2 => exp2, OpenCL.half_exp10 => exp10,
            OpenCL.half_log => log, OpenCL.half_log2 => log2, OpenCL.half_log10 => log10,
            OpenCL.half_recip => inv, OpenCL.half_rsqrt => x -> 1 / sqrt(x),
            OpenCL.half_sqrt => sqrt,
        ]
        xi = f in (OpenCL.half_log, OpenCL.half_log2, OpenCL.half_log10) ? x + 1.0f0 : x
        @test call_on_device(f, xi) ≈ ref(xi) rtol = 2.0f-3
    end
    @test call_on_device(OpenCL.half_divide, x, y) ≈ x / y rtol = 2.0f-3
    @test call_on_device(OpenCL.half_powr, x, y) ≈ x^y rtol = 2.0f-3
end

# Base compares rationals using the 128-bit products of their numerators and denominators,
# which GPUToolbox computes in 64-bit words instead
@testset "rational comparisons" begin
    xs = Float32[0, -1, 1.4, 1.5, 1.6, Inf, NaN]
    # Construct the rational on the host: its checked arithmetic is unsupported by the
    # Khronos translator, independently of the comparison being tested.
    q = 3 // 2
    @test Array(map(x -> x < q, CLArray(xs))) == (xs .< q)

    qs = [1//3, -5//7, 3//2, typemax(Int)//2, 2^40//3, -typemax(Int)//(2^40 + 1)]
    ns = [0, -1, 2, 2^35, typemax(Int), typemin(Int)]
    fs = Float32[0.3, -0.7, 1.5, 2f0^62, 3.6f11, -Inf]
    for op in (<, <=, cmp)
        @test Array(op.(CLArray(qs), CLArray(fs))) == op.(qs, fs)
        @test Array(op.(CLArray(fs), CLArray(qs))) == op.(fs, qs)
    end
    for op in (<, <=)
        @test Array(op.(CLArray(qs), CLArray(reverse(qs)))) == op.(qs, reverse(qs))
        @test Array(op.(CLArray(qs), CLArray(ns))) == op.(qs, ns)
        @test Array(op.(CLArray(ns), CLArray(qs))) == op.(ns, qs)
    end
end

# Base throws some of `Rational`'s errors with a formatted message, which doesn't compile, so
# GPUToolbox's overrides throw them with a constant one. Without those, kernels that construct
# a rational with a negative denominator (Julia 1.10) or negate one (1.10 and 1.11) fail.
@testset "rational arithmetic" begin
    xs = [1//3, -5//7, 3//2, 2//-9]
    ys = [2//5, 7//3, -1//4, 9//2]
    zs = [-1//2, 1//7, 3//8, 1//1]
    @test Array(map(muladd, CLArray(xs), CLArray(ys), CLArray(zs))) == muladd.(xs, ys, zs)
    @test Array(map(-, CLArray(xs))) == -xs
    @test Array(map((n, d) -> n // d, CLArray([1, 3, -4]), CLArray([-2, 6, -8]))) ==
          [-1//2, 1//2, 1//2]
end

builtin_attributes_kernel(a) = (@inbounds a[get_global_id(1)] = get_group_id(1); return)
@testset "built-in declarations" begin
    a = CLArray(zeros(Int, 4))
    ir = sprint(io -> @device_code_llvm io=io dump_module=true optimize=false @opencl launch=false builtin_attributes_kernel(a))
    attrs = match(r"declare .*__spirv_BuiltInWorkgroupId.*\(i32[^)]*\) (?:local_unnamed_addr )?#(\d+)", ir)
    @test attrs !== nothing
    group = match(Regex("attributes #$(attrs[1]) = \\{([^}]*)\\}"), ir)[1]
    @test issubset(["nofree", "nosync", "nounwind", "speculatable", "willreturn"], split(group))
    # Enzyme's type analysis needs to know the result is an integer
    @test occursin(r"declare \"enzyme_type\"=\"\{\[-1\]:Integer\}\" i64 @_Z26__spirv_BuiltInWorkgroupIdi", ir)
end

# truncating the 3-D builtins used to produce loads of vector types SPIR-V doesn't have
function truncated_builtins_kernel(a, b, c)
    # only the last work-item writes
    if get_global_id(1) == get_global_size(1) && get_global_id(2) == get_global_size(2) &&
       get_global_id(3) == get_global_size(3)
        @inbounds for d in 1:3
            a[d] = get_local_id(d) % Int8
            a[3 + d] = get_local_size(d) % Int8
            b[d] = get_group_id(d) % Int32
            b[3 + d] = get_num_groups(d) % Int32
            c[d] = get_global_id(d) % UInt16
            c[3 + d] = get_global_size(d) % UInt16
        end
    end
    return
end
@testset "truncated work-item builtins" begin
    a = CLArray(zeros(Int8, 6))
    b = CLArray(zeros(Int32, 6))
    c = CLArray(zeros(UInt16, 6))
    @opencl global_size = (4, 6, 4) local_size = (2, 3, 4) truncated_builtins_kernel(a, b, c)
    @test Array(a) == [2, 3, 4, 2, 3, 4]
    @test Array(b) == [2, 2, 1, 2, 2, 1]
    @test Array(c) == [4, 6, 4, 4, 6, 4]
end

if cl.sub_groups_supported(cl.device())

struct SubgroupData
    sub_group_size::UInt32
    max_sub_group_size::UInt32
    num_sub_groups::UInt32
    sub_group_id::UInt32
    sub_group_local_id::UInt32
end
function test_subgroup_kernel(results)
    i = get_global_id(1)

    if i <= length(results)
        @inbounds results[i] = SubgroupData(
            get_sub_group_size(),
            get_max_sub_group_size(),
            get_num_sub_groups(),
            get_sub_group_id(),
            get_sub_group_local_id()
        )
    end
    return
end

cl.sub_groups_supported(cl.device()) && @testset "Sub-groups" begin
    sg_size = cl.sub_group_size(cl.device())

    @testset "Indexing intrinsics" begin
        # Test with small kernel
        sg_n = 2
        local_size = sg_size * sg_n
        numworkgroups = 2
        N = local_size * numworkgroups

        results = CLVector{SubgroupData}(undef, N)
        kernel = @opencl launch = false test_subgroup_kernel(results)

        kernel(results; local_size, global_size=N)

        host_results = Array(results)

        # Verify results make sense
        for (i, sg_data) in enumerate(host_results)
            @test sg_data.sub_group_size == sg_size
            @test sg_data.max_sub_group_size == sg_size
            @test sg_data.num_sub_groups == sg_n

            # Group ID should be 1-based
            expected_sub_group = div(((i - 1) % local_size), sg_size) + 1
            @test sg_data.sub_group_id == expected_sub_group

            # Local ID should be 1-based within group
            expected_sg_local = ((i - 1) % sg_size) + 1
            @test sg_data.sub_group_local_id == expected_sg_local
        end
    end

    @testset "shuffle idx" begin
        function shfl_idx_kernel(d)
            i = get_sub_group_local_id()
            j = get_sub_group_size() - i + 0x1

            d[i] = sub_group_shuffle(d[i], j)

            return
        end

        @testset for T in cl.sub_group_shuffle_supported_types(cl.device())
            a = rand(T, sg_size)
            d_a = CLArray(a)
            @opencl local_size = sg_size global_size = sg_size shfl_idx_kernel(d_a)
            @test Array(d_a) == reverse(a)
        end
    end
    @testset "shuffle xor" begin
        function shfl_xor_kernel(in)
            i = get_sub_group_local_id()

            new_val = sub_group_shuffle_xor(in[i], 1)

            in[i] = new_val
            return
        end

        # tests that each pair of values a get swapped using sub_group_shuffle_xor
        @testset for T in cl.sub_group_shuffle_supported_types(cl.device())
            in = rand(T, sg_size)
            idxs = xor.(0:(sg_size - 1), 1) .+ 1
            d_in = CLArray(in)
            @opencl local_size = sg_size global_size = sg_size shfl_xor_kernel(d_in)
            @test Array(d_in) == in[idxs]
        end
    end
    @testset "shuffle out of range" begin
        # an out-of-range lane gives an undefined value rather than an error
        function shfl_up_kernel(d)
            i = get_sub_group_local_id()
            val = sub_group_shuffle(d[i], i - 1)
            if i > 1
                d[i] = val
            end
            return
        end

        @testset for T in cl.sub_group_shuffle_supported_types(cl.device())
            a = rand(T, sg_size)
            d_a = CLArray(a)
            @opencl local_size = sg_size global_size = sg_size shfl_up_kernel(d_a)
            @test Array(d_a) == [a[1]; a[1:(end - 1)]]
        end
    end
    @testset "shuffle of a divergent value" begin
        # without `convergent`, the optimizer duplicates the shuffle into both arms of the
        # branch that computes its argument, so the work-items call it separately
        function divergent_shfl_kernel(out, in, m)
            i = get_sub_group_local_id()
            x = i <= m ? (@inbounds in[i]) : Int32(0)
            r = sub_group_shuffle(x, 1)
            if i <= m
                @inbounds out[i] = r
            end
            return
        end
        m = sg_size ÷ 2
        a = Int32.(rand(1:20, sg_size))
        d_out = CLArray(zeros(Int32, sg_size))
        @opencl local_size = sg_size global_size = sg_size divergent_shfl_kernel(d_out, CLArray(a), m)
        @test Array(d_out)[1:m] == fill(a[1], m)
    end
    # spirv2clc, which translates SPIR-V to OpenCL C for the OpenCL C program backend, doesn't
    # implement the instructions of the votes, ballots and collectives (OpGroupAll, OpGroupAny,
    # OpGroupBroadcast, OpGroupIAdd etc., and the GroupNonUniformBallot capability)
    uses_spirv2clc = OpenCL.resolve_program_backend(cl.device(), OpenCL.program_backend()) !== :spirv
    if uses_spirv2clc
        @test_skip "sub-group votes and collectives through spirv2clc"
    else
        @testset "any/all" begin
            function vote_kernel(out, pred)
                i = get_sub_group_local_id()
                out[i, 1] = sub_group_any(pred[i])
                out[i, 2] = sub_group_all(pred[i])
                return
            end

            @testset "$name" for (name, pred) in (
                    "none" => falses(sg_size), "all" => trues(sg_size),
                    "some" => [i % 3 == 1 for i in 1:sg_size],
                )
                d_out = CLArray(zeros(Bool, sg_size, 2))
                @opencl local_size = sg_size global_size = sg_size vote_kernel(d_out, CLArray(collect(pred)))
                out = Array(d_out)
                @test all(==(any(pred)), out[:, 1])
                @test all(==(all(pred)), out[:, 2])
            end

            # the predicate comes from a short-circuiting `&&` and is used again after the vote:
            # without `convergent`, jump threading duplicates the vote into both arms of the
            # `&&` (one of them with a constant `false` predicate), so the work-items of the
            # sub-group call it separately (PoCL then returns `false` to all of them)
            function divergent_vote_kernel(out, a, b, n)
                i = get_sub_group_local_id() % Int32
                n_any = Int32(0)
                n_all = Int32(0)
                m = Int32(0)
                @inbounds while m < n
                    j = ((i - Int32(1) + m) % n) + Int32(1)
                    pred = a[i] > 0.0f0 && b[j] > 0.0f0
                    if sub_group_any(pred)
                        n_any += pred ? Int32(2) : Int32(1)
                    end
                    if sub_group_all(pred)
                        n_all += pred ? Int32(2) : Int32(1)
                    end
                    m += Int32(1)
                end
                @inbounds out[i, 1] = n_any
                @inbounds out[i, 2] = n_all
                return
            end
            a = Float32[isodd(i) for i in 1:sg_size]
            b = ones(Float32, sg_size)
            d_out = CLArray(zeros(Int32, sg_size, 2))
            @opencl local_size = sg_size global_size = sg_size divergent_vote_kernel(d_out, CLArray(a), CLArray(b), Int32(sg_size))
            out = Array(d_out)
            @test out[:, 1] == [isodd(i) ? 2sg_size : sg_size for i in 1:sg_size]
            @test all(==(0), out[:, 2])
        end
        "cl_khr_subgroup_ballot" in cl.device().extensions && @testset "ballot" begin
            function ballot_kernel(out, pred)
                i = get_sub_group_local_id()
                mask = sub_group_ballot(pred[i])
                for j in 1:4
                    out[i, j] = mask[j].value
                end
                return
            end

            pred = [i % 3 == 1 || i == sg_size for i in 1:sg_size]
            d_out = CLArray(zeros(UInt32, sg_size, 4))
            @opencl local_size = sg_size global_size = sg_size ballot_kernel(d_out, CLArray(pred))
            expected = zeros(UInt32, 4)
            for i in 1:sg_size
                pred[i] && (expected[(i - 1) ÷ 32 + 1] |= UInt32(1) << ((i - 1) % 32))
            end
            out = Array(d_out)
            @test all(i -> out[i, :] == expected, 1:sg_size)
        end
        @testset "collectives" begin
            function collective_kernel(out, in, lane)
                i = get_sub_group_local_id()
                x = in[i]
                out[i, 1] = sub_group_reduce_add(x)
                out[i, 2] = sub_group_reduce_min(x)
                out[i, 3] = sub_group_reduce_max(x)
                out[i, 4] = sub_group_scan_inclusive_add(x)
                out[i, 5] = sub_group_scan_exclusive_add(x)
                out[i, 6] = sub_group_scan_inclusive_max(x)
                out[i, 7] = sub_group_scan_exclusive_min(x)
                out[i, 8] = sub_group_broadcast(x, lane)
                return
            end

            lane = min(3, sg_size)
            types = [Int32, UInt32, Int64, UInt64, Float32]
            "cl_khr_fp16" in cl.device().extensions && push!(types, Float16)
            "cl_khr_fp64" in cl.device().extensions && push!(types, Float64)
            @testset for T in types
                # small integers, so that the sums are exact
                a = T.(rand(1:20, sg_size))
                d_out = CLArray(zeros(T, sg_size, 8))
                @opencl local_size = sg_size global_size = sg_size collective_kernel(d_out, CLArray(a), lane)
                out = Array(d_out)
                @test all(==(sum(a)), out[:, 1])
                @test all(==(minimum(a)), out[:, 2])
                @test all(==(maximum(a)), out[:, 3])
                @test out[:, 4] == cumsum(a)
                @test out[:, 5] == [zero(T); cumsum(a)[1:(end - 1)]]
                @test out[:, 6] == accumulate(max, a)
                # the exclusive scan of the first work-item is the identity, `typemax` for `min`
                @test out[2:end, 7] == accumulate(min, a)[1:(end - 1)]
                @test out[1, 7] == (T <: AbstractFloat ? T(Inf) : typemax(T))
                @test all(==(a[lane]), out[:, 8])
            end

            # the values come from a divergent branch: without `convergent`, the optimizer
            # duplicates the collective into both arms of the branch, which call it separately
            function divergent_reduce_kernel(out, in, m)
                i = get_sub_group_local_id()
                x = i <= m ? (@inbounds in[i]) : Int32(0)
                r = sub_group_reduce_add(x)
                if i <= m
                    @inbounds out[i] = r
                end
                return
            end
            m = sg_size ÷ 2
            a = Int32.(rand(1:20, sg_size))
            d_out = CLArray(zeros(Int32, sg_size))
            @opencl local_size = sg_size global_size = sg_size divergent_reduce_kernel(d_out, CLArray(a), m)
            @test all(==(sum(a[1:m])), Array(d_out)[1:m])

            # the same with a bounds check, whose (never taken) early exit made PoCL 7.2 peel
            # the first work-item of the region, which then read a separate copy of the
            # collective's scratch memory (pocl/pocl#2239, in pocl_jll 7.2.1+1)
            function divergent_checked_reduce_kernel(out, in, m)
                i = get_sub_group_local_id()
                x = i <= m ? in[i] : Int32(0)
                out[i] = sub_group_reduce_add(x)
                return
            end
            d_out = CLArray(zeros(Int32, sg_size))
            @opencl local_size = sg_size global_size = sg_size divergent_checked_reduce_kernel(d_out, CLArray(a), m)
            @test all(==(sum(a[1:m])), Array(d_out))
        end
    end
end
end # if cl.sub_groups_supported(cl.device())

@testset "SIMD - $N x $T" for N in [2, 3, 4, 8, 16], T in float_types
    # codegen emits i48 here, which SPIR-V doesn't support
    # XXX: fix upstream?
    T == Float16 && N == 3 && continue

    # XXX: PoCL's SPIR-V wrappers assume the System V calling convention for vectors wider
    #      than the CPU's vector registers, so on Windows these calls fail to link. that
    #      width depends on the CPU, so skip anything wider than 128 bits. OpenCL C is fine.
    #      (JuliaGPU/OpenCL.jl#534)
    Sys.iswindows() && nextpow(2, N) * sizeof(T) > 16 &&
        cl.platform().name == "Portable Computing Language" &&
        OpenCL.resolve_program_backend(cl.device(), OpenCL.program_backend()) === :spirv &&
        continue

    v = Vec{N, T}(ntuple(_ -> rand(T), N))

    # unary ops: sin, cos, sqrt
    a = call_on_device(sin, v)
    @test all(a[i] ≈ sin(v[i]) for i in 1:N)

    b = call_on_device(cos, v)
    @test all(b[i] ≈ cos(v[i]) for i in 1:N)

    c = call_on_device(sqrt, v)
    @test all(c[i] ≈ sqrt(v[i]) for i in 1:N)

    # binary ops: max, hypot
    w = Vec{N, T}(ntuple(_ -> rand(T), N))
    d = call_on_device(max, v, w)
    @test all(d[i] == max(v[i], w[i]) for i in 1:N)

    h = call_on_device(hypot, v, w)
    @test all(h[i] ≈ hypot(v[i], w[i]) for i in 1:N)

    # ternary op: fma
    x = Vec{N, T}(ntuple(_ -> rand(T), N))
    e = call_on_device(fma, v, w, x)
    @test all(e[i] ≈ fma(v[i], w[i], x[i]) for i in 1:N)

    # round: ties to even, unlike OpenCL's `round` (JuliaGPU/OpenCL.jl#648)
    ties = (T(-2.5), T(-0.5), T(0.5), T(1.5), T(2.5))
    r = Vec{N, T}(ntuple(i -> ties[mod1(i, length(ties))], N))
    round_result = call_on_device(round, r)
    @test all(round_result[i] === round(r[i]) for i in 1:N)

    # rem: truncated quotient, unlike OpenCL's `remainder` (JuliaGPU/OpenCL.jl#648)
    num = (T(5.5), T(-5.5), T(3.75), T(-3.75), T(7))
    den = (T(2), T(2), T(-1), T(-1), T(4))
    rx = Vec{N, T}(ntuple(i -> num[mod1(i, length(num))], N))
    ry = Vec{N, T}(ntuple(i -> den[mod1(i, length(den))], N))
    rem_result = call_on_device(rem, rx, ry)
    @test all(rem_result[i] === rem(rx[i], ry[i]) for i in 1:N)

    # special cases: ilogb, ldexp, ^ with Int32, rootn
    v_pos = Vec{N, T}(ntuple(_ -> rand(T) + T(1), N))
    @test call_on_device(OpenCL.ilogb, v_pos) isa Vec{N, Int32}

    k = Vec{N, Int32}(ntuple(_ -> rand(Int32.(-5:5)), N))
    @test let
        ldexp_result = call_on_device(ldexp, v_pos, k)
        all(ldexp_result[i] ≈ ldexp(v_pos[i], k[i]) for i in 1:N)
    end

    base = Vec{N, T}(ntuple(_ -> rand(T) + T(0.5), N))
    exp_int = Vec{N, Int32}(ntuple(_ -> rand(Int32.(0:3)), N))
    @test let
        pow_result = call_on_device(^, base, exp_int)
        all(pow_result[i] ≈ base[i] ^ exp_int[i] for i in 1:N)
    end

    rootn_base = Vec{N, T}(ntuple(_ -> rand(T) * T(10) + T(1), N))
    rootn_n = Vec{N, Int32}(ntuple(_ -> rand(Int32.(2:4)), N))
    @test call_on_device(OpenCL.rootn, rootn_base, rootn_n) isa Vec{N, T}

    # SpecialFunctions
    @test let
        erf_result = call_on_device(SpecialFunctions.erf, v)
        all(erf_result[i] ≈ SpecialFunctions.erf(v[i]) for i in 1:N)
    end
    @test let
        gamma_result = call_on_device(SpecialFunctions.gamma, base)
        all(gamma_result[i] ≈ SpecialFunctions.gamma(base[i]) for i in 1:N)
    end

    # special cases: nan
    nan_code = Vec{N, Base.uinttype(T)}(ntuple(_ -> rand(Base.uinttype(T)), N))
    nan_result = call_on_device(OpenCL.nan, nan_code)
    @test all(isnan(nan_result[i]) for i in 1:N)
end

end

@testset "devices without Float64" begin
    # Base computes some single-precision math in double precision; on devices that lack
    # it, GPUToolbox's overrides are used instead. Compile for such a device by disabling
    # Float64 support (which makes the compiler reject any use of it).
    config = OpenCL.compiler_config(cl.device())
    target = GPUCompiler.SPIRVCompilerTarget(;
        (field => getfield(config.target, field) for field in fieldnames(GPUCompiler.SPIRVCompilerTarget))...,
        supports_fp64=false)
    config = GPUCompiler.CompilerConfig(config; target)
    kernel(out, f, args...) = (@inbounds out[] = f(args...); return)
    for (f, T, args) in ((div, Float32, (Float32, Float32)), (sind, Float32, (Float32,)),
                         (inv, ComplexF32, (ComplexF32,)))
        tt = Tuple{CLDeviceArray{T,0,AS.CrossWorkgroup}, typeof(f), args...}
        job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(kernel), tt), config)
        # (in the IR's context, which isn't Julia's with GPUCompiler's llvmgpu toolchain)
        @test GPUCompiler.compile(:llvm, job) do ir, meta
            meta !== nothing
        end
    end
end
