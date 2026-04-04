using Pkg
Pkg.add("PackageCompiler")

using PackageCompiler

# AMDGPU is excluded — it requires ROCm libs at precompile time which are not
# present in the build container. It loads fine at runtime via the bind mount.
create_sysimage(
    [:SemanticNBody, :JSON3, :KernelAbstractions, :Mosquitto, :StructTypes];
    sysimage_path="sysimage.so",
    precompile_execution_file="test/runtests.jl",
    cpu_target="generic",
)

println("Sysimage built successfully at sysimage.so")
