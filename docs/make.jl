using Documenter
using PointCounting

@info "Building PointCounting manual" julia=VERSION documenter=pkgversion(Documenter) project=Base.active_project() source=pathof(PointCounting)

makedocs(;
    root=@__DIR__,
    sitename="PointCounting.jl",
    modules=[PointCounting],
    checkdocs=:exports,
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        edit_link=:commit,
    ),
    pages=[
        "Home" => "index.md",
        "Tutorial" => "tutorial.md",
        "API reference" => "api.md",
        "Algorithms" => "algorithms.md",
    ],
)
