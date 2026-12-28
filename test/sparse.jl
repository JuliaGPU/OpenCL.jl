using SparseArrays
using SparseArrays: getcolptr
using GPUArrays
using Adapt
using GPUArrays: GPUSparseMatrixCSC, GPUSparseMatrixCSR
using LinearAlgebra
using StaticArrays

# conversions to dense arrays run a kernel, which can only use a `cl.Buffer` by its address
const dense_buffers = cl.bda_supported(cl.device())

@testset "adapt" begin
    A = sprand(Float32, 10, 8, 0.3)
    dA = adapt(CLArray, A)
    @test dA isa CLSparseMatrixCSC{Float32,Int64}
    @test SparseMatrixCSC(dA) == A
    dA = adapt(CLArray{Float32,1,cl.Buffer}, A)
    @test dA.colPtr isa CLVector{Int64,cl.Buffer}
    @test adapt(Array, dA) == A
    @test adapt(CLSparseMatrixCSR{Float32,Int32}, A) isa CLSparseMatrixCSR{Float32,Int32}
end

@testset "constructors" begin
    A = sprand(Float32, 10, 8, 0.3)
    for S in (CLSparseMatrixCSR, CLSparseMatrixCSC, CLSparseMatrixCOO)
        dA = S(A)
        @test dA isa S{Float32,Int64}
        @test SparseMatrixCSC(dA) == A
        # Float64 values must be converted before the upload
        dA = S{Float32,Int32}(SparseMatrixCSC{Float64}(A))
        @test dA isa S{Float32,Int32}
        @test SparseMatrixCSC(dA) == A
        @test S{Float32}(SparseMatrixCSC{Float64}(A)) isa S{Float32,Int64}
        @test SparseMatrixCSC(S(CLArray(Matrix(A)))) == A
        @test S(CLArray(Matrix(A))) isa S{Float32,Int32}
        @test SparseMatrixCSC(S(adapt(CLArray, A))) == A
        B = S(GPUArrays.sparse_buffers(dA)..., size(dA))
        @test B isa S{Float32,Int32}
        @test nonzeros(B) === nonzeros(dA)
        @test CLArray(dA) isa CLMatrix{Float32}
        @test Array(CLArray(dA)) == Matrix(A)
        @test CLArray{ComplexF32}(dA) isa CLMatrix{ComplexF32}
        if dense_buffers
            @test CLArray{Float32,2,cl.Buffer}(dA) isa CLMatrix{Float32,cl.Buffer}
        end
    end
    # like for dense arrays, the type of memory is kept unless it is specified
    if dense_buffers
        dA = adapt(CLArray{<:Any,<:Any,cl.Buffer}, A)
        @test CLArray(dA) isa CLMatrix{Float32,cl.Buffer}
        @test CLArray(transpose(dA)) isa CLMatrix{Float32,cl.Buffer}
    end

    x = sprand(Float32, 20, 0.3)
    @test CLSparseVector(x) isa CLSparseVector{Float32,Int64}
    @test CLSparseVector{Float32,Int32}(SparseVector{Float64}(x)) isa CLSparseVector{Float32,Int32}
    @test Array(CLArray(CLSparseVector(x))) == Vector(x)
end

@testset "constructors with wrapped host inputs" begin
    A = sprand(Float64, 6, 6, 0.4)
    A32 = SparseMatrixCSC{Float64,Int32}(A)
    for S in (CLSparseMatrixCSR, CLSparseMatrixCSC, CLSparseMatrixCOO)
        for f in (transpose, adjoint, Symmetric, UpperTriangular, X -> view(X, 2:4, :))
            ref = Float32.(Matrix(f(A)))
            for (dA, Ti) in ((S{Float32}(f(A)), Int64), (S{Float32}(f(A32)), Int32),
                             (S{Float32}(f(Matrix(A))), Int32), (S{Float32,Int32}(f(A)), Int32),
                             (S(f(SparseMatrixCSC{Float32}(A))), Int64))
                @test dA isa S{Float32,Ti}
                @test Array(dA) == ref
            end
        end
    end
    for (dx, x) in ((CLSparseVector(1:3), 1:3), (CLSparseVector{Float32}(0.0:2.0), 0:2),
                    (CLSparseVector{Float32}(['A', '\0']), [65, 0]),
                    (CLSparseVector{Float32}(view(A, :, 2)), Float32.(A[:, 2])))
        @test dx isa CLSparseVector
        @test Array(dx) == x
    end
end

@testset "banded host matrices" begin
    # the dense equivalent wouldn't fit in memory
    n = 200_000
    for A in (Diagonal(ones(Float32, n)), Bidiagonal(ones(Float32, n), ones(Float32, n - 1), :U),
              SymTridiagonal(ones(Float32, n), ones(Float32, n - 1)))
        dA = CLSparseMatrixCSR(A)
        @test dA isa CLSparseMatrixCSR{Float32,Int32}
        @test SparseMatrixCSC(dA) == sparse(A)
    end
    # like for dense input, values are converted first, and zeros are dropped
    @test nnz(CLSparseMatrixCSR{Float32}(Diagonal(['A', '\0']))) == 1
end

@testset "densify wrapped matrices" begin
    # a nonsymmetric matrix with a complex diagonal, where every wrapper gives another result
    A = sprand(ComplexF32, 6, 6, 0.3) + im * I
    A[1, 2], A[2, 1] = 1 + 2im, 3 + 4im
    for S in (CLSparseMatrixCSR, CLSparseMatrixCSC, CLSparseMatrixCOO)
        for f in (transpose, adjoint, X -> Symmetric(X, :U), X -> Symmetric(X, :L),
                  X -> Hermitian(X, :U), X -> Hermitian(X, :L), UpperTriangular, UnitLowerTriangular,
                  X -> UpperTriangular(X'))
            dB = CLArray(f(S(A)))
            @test dB isa CLMatrix{ComplexF32}
            @test Array(dB) == Array(f(A))
        end
        if dense_buffers
            dA = CLArray{ComplexF32,2,cl.Buffer}(S(A)')
            @test dA isa CLMatrix{ComplexF32,cl.Buffer}
            @test Array(dA) == Array(A')
        end
    end
end

# changing the layout of a matrix must not transpose its elements
@testset "elements of type $E" for E in (SMatrix{2,2,Float32,4}, SMatrix{2,3,Float32,6})
    P = sprand(6, 5, 0.4)
    A = SparseMatrixCSC(size(P)..., getcolptr(P), rowvals(P), [rand(E) for _ in 1:nnz(P)])
    dA = CLSparseMatrixCSR(A)
    @test dA isa CLSparseMatrixCSR{E,Int64}
    @test SparseMatrixCSC(dA) == A
    @test SparseMatrixCSC(adapt(CLArray, A)) == A
    x = [rand(SVector{size(E, 2),Float32}) for _ in 1:5]
    @test Array(dA * CLArray(x)) ≈ A * x
    for S in (CLSparseMatrixCSR, CLSparseMatrixCSC, CLSparseMatrixCOO)
        dB = S(A)
        @test dB isa S{E}
        @test SparseMatrixCSC(dB) == A
        @test SparseMatrixCSC(S{E,Int32}(A)) == A
        @test SparseMatrixCSC(S(dA)) == A
        @test Array(CLArray(dB)) == Array(A)
        for f in (transpose, adjoint)
            @test SparseMatrixCSC(S(f(dA))) == copy(f(A))
            @test Array(CLArray(f(dB))) == Array(f(A))
        end
    end
end

@testset "dense broadcasts into sparse destinations" begin
    A = GPUSparseMatrixCSC(CLArray(Int32[1,2,3]), CLArray(Int32[1,2]),
                          CLArray(Float32[1,2]), (2,2))
    D = CLArray(ones(Float32,2,2))
    @test_throws ArgumentError copyto!(A, Base.Broadcast.broadcasted(identity,D))
    @test_throws ArgumentError (A .= D)
    @test Array(A) == Float32[1 0; 0 2]
end

@testset "$S with 64-bit pointers and 32-bit indices" for
        (S, Alias) in ((GPUSparseMatrixCSR, CLSparseMatrixCSR), (GPUSparseMatrixCSC, CLSparseMatrixCSC))
    H = sprand(Float32, 30, 30, 0.2) + I
    narrow = Alias{Float32,Int32}(H)
    ptr, ind, val = GPUArrays.sparse_buffers(narrow)
    A = S(CLVector{Int64}(ptr), ind, val, size(H))
    @test narrow isa Alias{Float32,Int32}
    @test !(A isa Alias)

    function matches(B, ref, Tp, Ti=Int32)
        GPUArrays.check_structure(B)
        ptr, ind, _ = GPUArrays.sparse_buffers(B)
        return ptr isa CLVector{Tp} && ind isa CLVector{Ti} && SparseMatrixCSC(B) ≈ ref
    end

    x = rand(Float32, 30)
    for op in (identity, transpose)
        @test Array(op(A) * CLArray(x)) ≈ op(H) * x
    end
    @test matches(A * A, H * H, Int64)
    @test matches(A * narrow, H * H, Int64)
    @test matches(A + A, 2H, Int64)
    @test matches(copy(transpose(A)), transpose(H), Int64)

    # an explicit index type also changes the pointer type
    for D in (CLSparseMatrixCSC, CLSparseMatrixCSR)
        @test matches(D(A), H, Int64)
        @test matches(D{ComplexF32}(A), H, Int64)
        @test matches(D(adapt(Array, A)), H, Int64)
        dA = D{Float32,Int32}(A)
        @test dA isa D{Float32,Int32}
        @test matches(dA, H, Int32)
    end
    @test matches(adapt(CLArray, A), H, Int64)

    @test which(CLArray{Float32,2}, Tuple{typeof(A)}).module === OpenCL
    @test Array(CLArray(A)) == H
    if dense_buffers
        @test CLArray{Float32,2,cl.Buffer}(A) isa CLMatrix{Float32,cl.Buffer}
    end
end
