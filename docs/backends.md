# Backends and counting methods

The PointCounting manual now contains the backend setup and counting examples.

- [Tutorial](src/tutorial.md) covers CPU, CUDA, Metal, prepared plans, and CUDA streaming.
- [API reference](src/api.md) lists the selectors, degree limits, and mixed Metal batch API.
- [Algorithms](src/algorithms.md) explains the methods and their preparation costs.

See the [test guide](../test/README.md) for correctness checks and the
[benchmark guide](../benchmarks/README.md) for performance measurements.

## Build the manual

Run from the repository root with Julia 1.13.

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html` after a local build. On a pull request, the
Documentation workflow uploads `pointcounting-manual-<commit>`. Download
and extract it, then serve the extracted directory with
`python3 -m http.server --bind 127.0.0.1 --directory <extracted-directory>`
and open `http://127.0.0.1:8000`. The artifact's `commit.txt` identifies the
source revision.

For public publishing, set the repository's Pages source to **GitHub
Actions**. The Documentation workflow deploys from `main` after Pages is
enabled. [GitHub Pages setup](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
