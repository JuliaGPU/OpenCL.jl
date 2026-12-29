# Sparse arrays

OpenCL.jl supports sparse vectors, and sparse matrices in compressed sparse row (CSR), compressed
sparse column (CSC) and coordinate (COO) format. They are the [sparse arrays of
GPUArrays.jl](https://juliagpu.github.io/GPUArrays.jl/stable/interface/#Sparse-arrays) with
`CLVector` storage, and work with the functions of SparseArrays and LinearAlgebra.

## Moving sparse arrays to the device

Use a constructor to copy a `SparseMatrixCSC` or `SparseVector` to the device in the format of your
choice:

```julia
using OpenCL, pocl_jll, SparseArrays

A = sprand(Float32, 1_000, 1_000, 0.01)    # SparseMatrixCSC{Float32,Int64}
dA = CLSparseMatrixCSR(A)                  # CLSparseMatrixCSR{Float32,Int64}
dx = CLSparseVector(sprand(Float32, 1_000, 0.1))
```

`CLSparseMatrixCSC` and `CLSparseMatrixCOO` work the same way. The types of the values and indices
stay as they are, unless you specify others. `Int32` indices take half the memory, and are faster on
most devices. For a device without support for `Float64`, choose another type for the values:

```julia
CLSparseMatrixCSR{Float32,Int32}(A)
CLSparseMatrixCSR{Float32}(sprand(10, 10, 0.1))    # Float64 on the host
```

`adapt(CLArray, A)`, from the Adapt.jl package, also copies sparse arrays to the device, and keeps their format: a
`SparseMatrixCSC` becomes a `CLSparseMatrixCSC`. Note that `CLArray(A)` makes a dense array.

The constructors also convert between sparse formats on the device, and make dense arrays sparse by
dropping their zeros. In the other direction, `CLArray(dA)` makes a dense array on the device. To copy
data back to the host, use `SparseMatrixCSC(dA)`, `SparseVector(dx)` or `Array(dA)`.

You can also assemble a sparse matrix from coordinates on the device. The values of repeated
coordinates are added together. The result is a CSC matrix unless you specify another format:

```julia
rows = CLArray(Int32[1, 2, 2, 3])
cols = CLArray(Int32[1, 1, 1, 3])
vals = CLArray(Float32[1, 2, 3, 4])
S = sparse(rows, cols, vals, 3, 3; fmt=:csr)
```

## Operations

Sparse arrays support products with dense and sparse arrays, broadcasting, reductions, and
indexing with ranges:

```julia
using LinearAlgebra

x = OpenCL.ones(Float32, size(dA, 2))
y = dA * x
mul!(y, dA, x, 2f0, 1f0)           # y = 2 * dA * x + y
dA * dA'
2 .* dA .+ dA
sum(dA; dims=1)
dA[1:10, :]
```

Triangular solves are not supported.

A broadcast over sparse arrays and scalars gives a sparse result if the function preserves zeros.
If it doesn't, or if one of the arguments is a dense array, the result is dense. Sparse results can
contain stored zeros, which `dropzeros!` removes.

You cannot assign individual entries. To change the stored values, modify `nonzeros(dA)`. To
change which entries are stored, assemble a new matrix or use a broadcast.

Kernels can take a sparse matrix and access its buffers. For example, this kernel sums each row of
a CSR matrix:

```julia
function rowsum_kernel(out, A)
    i = get_global_id(1)
    acc = 0f0
    for k in A.rowPtr[i]:A.rowPtr[i+1]-1
        acc += A.nzVal[k]
    end
    out[i] = acc
    return
end

out = OpenCL.zeros(Float32, size(dA, 1))
@opencl global_size=length(out) rowsum_kernel(out, dA)
```

## Choosing a format

- **CSR** stores the entries of each row together. Use it for `A * x` and `A * D`, where `x` and
  `D` are dense.
- **CSC** stores the entries of each column together. Use it for `transpose(A) * x` and `D * A`.
- **COO** stores the row and column of each entry. Its entries are in the same order as those of
  CSR, so converting between the two requires no sorting.

Converting between CSR and CSC requires sorting the entries. So does every `transpose(A) * x` with
a CSR matrix, and every `A * x` with a CSC matrix. To repeat a product with the transpose of a CSR
matrix, compute `At = copy(transpose(A))` once and use `At * x`.
