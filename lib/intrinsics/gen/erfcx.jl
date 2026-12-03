# Generates the polynomial coefficients used by `erfcx_impl` in
# lib/intrinsics/ext/SPIRVIntrinsicsSpecialFunctionsExt.jl. See that
# file for mathematical details.
#
# From lib/intrinsics, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/erfcx.jl
#

using SpecialFunctions

setprecision(BigFloat, 512)

const K = big(4)

function g(q::BigFloat)
    q == -1 && return (2 - 2 / sqrt(big(π))) * K / 2   # limit as a → 0
    q == 1 && return (2 / sqrt(big(π)) - 1) / 2        # limit as a → ∞
    a = K * (1 + q) / (1 - q)
    return ((1 + 2a) * erfcx(a) - 1) / (1 + q)
end

function chebcoefs(f, N)
    nodes = [cos(big(π) * (j + big(1) / 2) / N) for j in 0:N-1]
    fv = f.(nodes)
    return [(k == 0 ? 1 : 2) / big(N) *
            sum(fv[j+1] * cos(big(π) * k * (j + big(1) / 2) / N) for j in 0:N-1) for k in 0:N-1]
end

function cheb2mono(c)
    n = length(c)
    T = [zeros(BigFloat, n) for _ in 1:n]
    T[1][1] = 1
    n > 1 && (T[2][2] = 1)
    for k in 3:n
        T[k][2:end] .= 2 .* T[k-1][1:end-1]
        T[k] .-= T[k-2]
    end
    return sum(c[k] .* T[k] for k in 1:n)
end

# Monomial coefficients in v of the degree-`deg` Chebyshev interpolant of f on [lo, hi].
function fit_mono(f, lo, hi, deg; N = 64)
    lo, hi = big(lo), big(hi)
    c = chebcoefs(u -> f((hi - lo) / 2 * u + (hi + lo) / 2), N)
    mu = cheb2mono(c[1:deg+1])            # in u = α v + β
    α = 2 / (hi - lo)
    β = -(hi + lo) / (hi - lo)
    m = zeros(BigFloat, deg + 1)
    for i in 0:deg, j in 0:i
        m[j+1] += mu[i+1] * binomial(big(i), big(j)) * α^j * β^(i - j)
    end
    return m
end

lo(deg) = fit_mono(g, -1, 0, deg)                 # in q
hi(deg) = fit_mono(t -> g(1 - t), 0, 1, deg)      # in t

for (T, dlo, dhi) in ((Float64, 18, 17), (Float32, 10, 9))
    println("erfcx_poly_lo(::Type{$T}) = (", join(repr.(T.(lo(dlo))), ", "), ")")
    println("erfcx_poly_hi(::Type{$T}) = (", join(repr.(T.(hi(dhi))), ", "), ")")
end
