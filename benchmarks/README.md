# Benchmark notes

`metal_matched.jl` runs reproducible, same-input comparisons on the functional
Metal device. It compares `ztrace` with Zech cubic counting at extension degrees
8, 10 and 11 on both a seeded generic surface and a depressed-cubic surface.
At degree 8, it also compares the quartic table method with the Zech
Frobenius/GCD method on the same seeded and structured genuinely quartic inputs.

Run it from the package root with:

```sh
julia --project=. benchmarks/metal_matched.jl
```

The script builds each method's tables once per field, warms each method, checks
the exact returned counts before timing, and writes three raw `evals=1` timing
samples per method/input to `metal-matched-results.csv` (change the count with
`POINTCOUNTING_BENCH_SAMPLES`). Table construction
time and logical table storage are recorded separately. Timed calls include the
polynomial coefficient/exponent upload, partial-counter allocation, kernel
launch, synchronization, and result transfer. BenchmarkTools host allocation
figures do not include Metal device allocations.

The generic evaluator remains useful as a portable host reference. On Metal,
the current device compiler returns inconsistent results for its generic
GF(3^n) polynomial-root kernel, so the public generic/cache fallback routes
through the exact Zech cubic or quartic implementation. CUDA continues to use
the existing generic and cached CUDA kernels. The small-field tests compare
each named Zech method with Oscar's CPU point count to provide an independent
correctness check.

Each row is written only after both methods agree on that same input. If a later
size is impractical or fails, the CSV retains the earlier completed rows and
their exact counts. Rows identify Julia, KernelAbstractions, Metal.jl, device,
field, surface, method, table setup/storage, allocations, and each timing
sample.

## Captured Metal run

Verified with Julia 1.13.2, KernelAbstractions 0.10.8, Metal.jl 1.12.1, on
`Metal.MTL.MTLDevice (object of type AGXG15CDevice)`. Every paired count
matched before timing. The CSV contains all three raw samples and exact counts.
Median count times are milliseconds; each timed count includes coefficient
upload, partial allocation, launch, synchronization, and result transfer.

| Degree | Cubic input | Exact count | ztrace median | Zech median |
| ---: | --- | ---: | ---: | ---: |
| 8 | seeded generic | 43,095,241 | 14.539 | 15.395 |
| 8 | depressed | 43,075,558 | 4.873 | 5.774 |
| 10 | seeded generic | 3,486,871,313 | 119.190 | 107.191 |
| 10 | depressed | 3,487,083,535 | 60.986 | 86.601 |
| 11 | seeded generic | 31,381,886,296 | 1,137.912 | 1,146.451 |
| 11 | depressed | 31,381,725,187 | 410.421 | 745.875 |

| Degree | Quartic input | Exact count | Table median | GCD median |
| ---: | --- | ---: | ---: | ---: |
| 8 | seeded generic | 43,053,149 | 25.048 | 57.628 |
| 8 | structured | 43,189,784 | 24.442 | 68.976 |

At degree 10 these surface counts exceed signed Int32; at degree 11 they
exceed UInt32 while remaining exact in Int64. At degree 8, the quartic table
took 71.952 s to build and stores 43,100,245 logical bytes; the Zech GCD table
took 0.038 s and stores 39,585 bytes. These setup and storage values are also
repeated in the raw CSV rows for each input.
