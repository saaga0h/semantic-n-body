using Pkg
Pkg.add("PackageCompiler")

using PackageCompiler

# AMDGPU and KernelAbstractions are excluded — KernelAbstractions transitively
# pulls in AMDGPU GPU bitcode (amdgcn intrinsics) which crashes the LLVM backend
# in the build container (no ROCm toolchain). Both load fine at runtime.
create_sysimage(
    [:SemanticNBody, :JSON3, :Mosquitto, :StructTypes];
    sysimage_path="sysimage.so",
    precompile_execution_file="test/runtests.jl",
    cpu_target="generic",
)

println("Sysimage built successfully at sysimage.so")
