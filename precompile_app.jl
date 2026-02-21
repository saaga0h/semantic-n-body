using Pkg
Pkg.add("PackageCompiler")

using PackageCompiler

create_sysimage(
    :SemanticNBody;
    sysimage_path="sysimage.so",
    precompile_execution_file="test/runtests.jl",
    cpu_target="generic",
)

println("Sysimage built successfully at sysimage.so")
