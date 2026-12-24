# sparse arrays: names for GPUArrays' types with `CLVector` storage, and constructors for them

using LinearAlgebra: LinearAlgebra, Transpose, Adjoint, Symmetric, Hermitian,
                     Diagonal, Bidiagonal, Tridiagonal, SymTridiagonal
using SparseArrays
using GPUArrays: GPUSparseVector, GPUSparseMatrixCSR, GPUSparseMatrixCSC, GPUSparseMatrixCOO

export CLSparseVector, CLSparseMatrixCSR, CLSparseMatrixCSC, CLSparseMatrixCOO

"""
    CLSparseVector{Tv,Ti}

A sparse vector on the device with values of type `Tv` and indices of type `Ti`.

Use `CLSparseVector(x)` to convert a dense or sparse vector, `CLSparseVector{Tv}(x)` to choose
the value type, or `CLSparseVector{Tv,Ti}(x)` to choose both types.

`CLSparseVector(nzInd, nzVal, n)` uses existing `CLVector`s without copying them. The indices
have to be sorted and unique.
"""
const CLSparseVector{Tv,Ti} = GPUSparseVector{Tv,Ti,<:CLVector{Ti},<:CLVector{Tv}}

"""
    CLSparseMatrixCSR{Tv,Ti}

A sparse matrix on the device in compressed sparse row format, with values of type `Tv` and row
pointers and column indices of type `Ti`. In this format, `A * x` reads each row directly.

Use `CLSparseMatrixCSR(A)` to convert a dense or sparse matrix, `CLSparseMatrixCSR{Tv}(A)` to
choose the value type, or `CLSparseMatrixCSR{Tv,Ti}(A)` to choose both types. Sparse input keeps
its index type by default, and dense input gets `Int32` indices if they fit.

`CLSparseMatrixCSR(rowPtr, colVal, nzVal, dims)` uses existing `CLVector`s without copying them.
The column indices have to be sorted and unique within each row.

GPUArrays also supports matrices with wider row pointers. They support the same operations, but
fall outside this alias.
"""
const CLSparseMatrixCSR{Tv,Ti} =
    GPUSparseMatrixCSR{Tv,Ti,<:CLVector{Ti},<:CLVector{Ti},<:CLVector{Tv}}

"""
    CLSparseMatrixCSC{Tv,Ti}

A sparse matrix on the device in compressed sparse column format, the layout of
`SparseMatrixCSC`. It suits `transpose(A) * x` and products with a dense matrix on the left.

Construct it like a [`CLSparseMatrixCSR`](@ref). `CLSparseMatrixCSC(colPtr, rowVal, nzVal, dims)`
uses existing `CLVector`s, where the row indices have to be sorted and unique within each column.
"""
const CLSparseMatrixCSC{Tv,Ti} =
    GPUSparseMatrixCSC{Tv,Ti,<:CLVector{Ti},<:CLVector{Ti},<:CLVector{Tv}}

"""
    CLSparseMatrixCOO{Tv,Ti}

A sparse matrix on the device in coordinate format: every stored value has a row and a column
index. Entries are sorted by row, then by column.

Construct it like a [`CLSparseMatrixCSR`](@ref). `CLSparseMatrixCOO(rowInd, colInd, nzVal, dims)`
uses existing `CLVector`s, whose coordinates have to be sorted and unique. For other coordinates,
use `sparse(rowInd, colInd, nzVal, m, n; fmt=:coo)`.
"""
const CLSparseMatrixCOO{Tv,Ti} = GPUSparseMatrixCOO{Tv,Ti,<:CLVector{Ti},<:CLVector{Tv}}

# including matrices whose pointers and indices have different types
const CLSparseMatrix{Tv,Ti} =
    Union{GPUSparseMatrixCSR{Tv,Ti,<:CLVector,<:CLVector{Ti},<:CLVector{Tv}},
          GPUSparseMatrixCSC{Tv,Ti,<:CLVector,<:CLVector{Ti},<:CLVector{Tv}},
          CLSparseMatrixCOO{Tv,Ti}}
const CLSparseWrapped{Tv} =
    Union{Transpose{Tv,<:CLSparseMatrix}, Adjoint{Tv,<:CLSparseMatrix},
          Symmetric{Tv,<:CLSparseMatrix}, Hermitian{Tv,<:CLSparseMatrix}}
const CLSparseTriangular{Tv} = LinearAlgebra.UpperOrLowerTriangular{Tv,
    <:Union{CLSparseMatrix, Transpose{<:Any,<:CLSparseMatrix}, Adjoint{<:Any,<:CLSparseMatrix}}}

# 32-bit indices take half the memory, and most devices are slower at 64-bit arithmetic
GPUArrays.sparse_indtype(::Type{<:CLVector}, ::Type{Ti}, n) where {Ti} =
    n <= typemax(Int32) ? Int32 : Ti


## constructors

const BandedMatrix = Union{Diagonal,Bidiagonal,Tridiagonal,SymTridiagonal}

# Convert host input before uploading it, as the device may not support its element type.
function host_convert(::Type{Tv}, ::Type{Ti}, A::AbstractArray{<:Any,N}) where {Tv,Ti,N}
    Adapt.unwrap_type(typeof(A)) <: Union{AbstractGPUArray,GPUArrays.AbstractGPUSparseArray} && return A
    S = A isa Union{SparseMatrixCSC,SparseVector} ? A :
        A isa BandedMatrix ? dropzeros!(sparse(AbstractMatrix{Tv}(A))) :
        sparse(issparse(A) ? A : Array{Tv}(A))
    return N == 1 ? SparseVector{Tv,Ti}(S) : SparseMatrixCSC{Tv,Ti}(S)
end
# sparse input keeps its index type, also if it is wrapped
input_indtype(A::AbstractSparseArray) = SparseArrays.indtype(A)
function input_indtype(A::AbstractArray)
    issparse(A) && return input_indtype(parent(A))
    n = A isa BandedMatrix ? 3 * size(A, 1) : length(A)
    return GPUArrays.sparse_indtype(CLVector, Int, max(size(A)..., n + 1))
end

for (alias, generic) in ((:CLSparseVector, :GPUSparseVector),
                         (:CLSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:CLSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:CLSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(A::AbstractArray) = $alias{eltype(A)}(A)
        $alias{Tv}(A::AbstractArray) where {Tv} =
            $generic{Tv}(adapt(CLArray, host_convert(Tv, input_indtype(A), A)))
        $alias{Tv,Ti}(A::AbstractArray) where {Tv,Ti} =
            $generic{Tv,Ti}(adapt(CLArray, host_convert(Tv, Ti, A)))
    end
end

# from buffers, which are borrowed
for (alias, generic) in ((:CLSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:CLSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:CLSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval $alias(p::CLVector{Ti}, i::CLVector{Ti}, v::CLVector, dims::NTuple{2,Integer}) where {Ti} =
        $generic(p, i, v, dims)
end
CLSparseVector(i::CLVector, v::CLVector, n::Integer) = GPUSparseVector(i, v, n)


## conversion to dense arrays

# The generic `CLArray` constructors would copy through the host. Keep the type of memory of the
# values, unless another is specified. (`sparse` materializes a triangular matrix on the device.)
sparse_memtype(A::GPUArrays.GPUSparseArray) = memtype(nonzeros(A))
sparse_memtype(A::AbstractArray) = sparse_memtype(parent(A))
densifiable(A) = A
densifiable(A::CLSparseTriangular) = sparse(A)
for (N, Sparse) in ((1, :CLSparseVector), (2, :CLSparseMatrix), (2, :CLSparseWrapped),
                    (2, :CLSparseTriangular))
    @eval begin
        CLArray{T,$N,M}(A::$Sparse) where {T,M} =
            copyto!(CLArray{T,$N,M}(undef, size(A)), densifiable(A))
        CLArray{T,$N}(A::$Sparse) where {T} = CLArray{T,$N,sparse_memtype(A)}(A)
    end
end
