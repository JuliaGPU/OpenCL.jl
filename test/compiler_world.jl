using GPUCompiler
using OpenCL: LLVM
using SIMD

# The compiler runs in the world at the end of OpenCL's `__init__`, for launches and
# reflection alike. Methods added to it afterwards, here or by packages loaded later, are
# ignored, while kernels are compiled in the caller's world.

const late_calls = Ref(0)
function GPUCompiler.get_interpreter(@nospecialize(job::OpenCL.OpenCLCompilerJob))
    late_calls[] += 1
    @invoke GPUCompiler.get_interpreter(job::CompilerJob)
end
function GPUCompiler.finish_ir!(@nospecialize(job::OpenCL.OpenCLCompilerJob),
                                mod::LLVM.Module, entry::LLVM.Function)
    late_calls[] += 1
    @invoke GPUCompiler.finish_ir!(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                                   entry::LLVM.Function)
end

# looked up by OpenCL itself rather than by GPUCompiler, on the launch path
function GPUCompiler.cached_results(::Type{OpenCL.OpenCLResults},
                                    @nospecialize(job::OpenCL.OpenCLCompilerJob))
    late_calls[] += 1
    @invoke GPUCompiler.cached_results(OpenCL.OpenCLResults::Type, job::CompilerJob)
end

function count_late(f)
    late_calls[] = 0
    f()
    late_calls[]
end

# an IO type defined after the compiler world
struct LateIO <: IO
    buf::IOBuffer
end
Base.unsafe_write(io::LateIO, p::Ptr{UInt8}, n::UInt) = unsafe_write(io.buf, p, n)
Base.write(io::LateIO, x::UInt8) = write(io.buf, x)

# a new kernel for every entry point, so that the launches compile
function new_kernel()
    mod = @eval module $(gensym())
        kernel(a) = (@inbounds a[1] += 1; return)
    end
    return Base.invokelatest(getproperty, mod, :kernel)
end
const tt = Tuple{CLDeviceVector{Int,1}}

const entry_points = [
    "@opencl" => f -> (@opencl f(CLArray([0]))),
    "code_typed" => f -> OpenCL.code_typed(f, tt),
    "code_warntype" => f -> OpenCL.code_warntype(devnull, f, tt),
    "code_llvm" => f -> OpenCL.code_llvm(devnull, f, tt; kernel=true),
    "code_native" => f -> OpenCL.code_native(devnull, f, tt; kernel=true),
    "return_type" => f -> OpenCL.return_type(f, tt),
    "@device_code_typed" => f -> (@device_code_typed @opencl launch=false f(CLArray([0]))),
    "@device_code_warntype" =>
        f -> (@device_code_warntype io=devnull @opencl launch=false f(CLArray([0]))),
    "@device_code_llvm" =>
        f -> (@device_code_llvm io=devnull @opencl launch=false f(CLArray([0]))),
    "@device_code_native" =>
        f -> (@device_code_native io=devnull @opencl launch=false f(CLArray([0]))),
    "@device_code" =>
        f -> mktempdir(dir -> (@device_code dir=dir @opencl launch=false f(CLArray([0])))),
]

@testset "late compiler methods are ignored by $name" for (name, entry) in entry_points
    f = new_kernel()
    @test count_late(() -> Base.invokelatest(entry, f)) == 0
end

@testset "kernels defined after loading" begin
    f = new_kernel()
    a = CLArray([41])
    Base.invokelatest() do
        @opencl f(a)
    end
    @test Array(a) == [42]
    @test OpenCL.return_type(f, tt) === Nothing
end

@testset "printing to an IO defined after loading" begin
    f = new_kernel()
    for code in (OpenCL.code_warntype, OpenCL.code_llvm, OpenCL.code_native)
        io = LateIO(IOBuffer())
        Base.invokelatest(code, io, f, tt)
        @test !isempty(take!(io.buf))
    end
    io = LateIO(IOBuffer())
    Base.invokelatest() do
        @device_code_llvm io=io @opencl launch=false f(CLArray([0]))
    end
    @test !isempty(take!(io.buf))
end

# SIMD is loaded after OpenCL, and so is SPIRVIntrinsics' extension for it, whose built-ins
# the compiler must still recognize
@testset "built-ins of an extension loaded after OpenCL" begin
    simd_kernel(out, x) = (@inbounds out[1] = sin(x); return)
    x = Vec{4,Float32}((1f0, 2f0, 3f0, 4f0))
    out = CLArray{Vec{4,Float32}}(undef, 1)
    llvm = sprint(io -> @device_code_llvm io=io @opencl simd_kernel(out, x))
    @test occursin("_Z3sinDv4_f", llvm)
    y = Array(out)[1]
    @test [y[i] for i in 1:4] ≈ sin.([1f0, 2f0, 3f0, 4f0])
end
