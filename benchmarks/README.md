# Matched Metal benchmarks

`metal_matched.jl` measures matching cubic and quartic methods on the same
polynomial inputs at the same field size. It checks that paired counts agree
before it records timings. Tables are built once per field. The CSVs report
table setup and selected array payload sizes separately from warmed count calls.

## Run

Use the resolved test environment, which declares Metal without making it a
required dependency of PointCounting:

```sh
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test benchmarks/metal_matched.jl
```

The script verifies the active project, manifest, loaded PointCounting source,
Metal extension source, and functional Metal backend. The CSV rows record
Julia, KernelAbstractions, Metal.jl, device, source commit, package plus
extension digest, benchmark script digest, and test environment digests. The
run log records the Julia system image. Each count uses three raw `evals=1`
samples by default. Set `POINTCOUNTING_BENCH_SAMPLES` to change the sample count.

The two CSVs are:

- `metal-matched-results.csv`: cubic ztrace and Zech counts at q8, q10 and q11;
  quartic degree-four table and Zech Frobenius/GCD counts at q8.
- `convenience-setup-results.csv`: q8 cubic convenience setup and end-to-end
  count timings, including the selected table and its array payload.

For a targeted rerun, `POINTCOUNTING_BENCH_CASES` accepts selectors such as
`q11:depressed-cubic:ztrace`. Set `POINTCOUNTING_BENCH_RESULT_PATH` and
`POINTCOUNTING_BENCH_CONVENIENCE_RESULT_PATH` to keep targeted output separate.
`POINTCOUNTING_BENCH_SETUP_ONLY=true` records the q8 cubic and quartic table
setup intervals without running count timings.

## Table payload in the CSVs

The `table_storage_bytes` column sums each included array's length times its
element size. The arrays included depend on the method.

- Cubic ztrace includes the Zech vector, the four orbit-leader arrays, and the
  trace bitset.
- Cubic Zech and quartic GCD include the Zech vector, the four orbit-leader
  arrays, and the two log-indexed case arrays.
- The quartic table includes the cubic ztrace arrays plus the two-dimensional
  root-count table and the cube-root log vector.

Total retained table memory also includes the Zech field's host log and
exponent vectors. The Zech and GCD tables also retain the element-indexed
case arrays in their `ZeroTable` and the host case arrays. Object headers and
allocator overhead are outside the array payload measurement.

## Recorded results

The full matched run used Julia 1.13.2, KernelAbstractions 0.10.9, Metal.jl
1.12.1, and the Apple M3 Max Metal device. Method samples include coefficient
upload, partial-counter allocation, kernel launch, synchronization and result
transfer. Times below are medians of the three raw samples.

| Degree | Cubic input | Count | ztrace | Zech |
| ---: | --- | ---: | ---: | ---: |
| 8 | seeded generic | 43,095,241 | 33.871 ms | 9.506 ms |
| 8 | depressed | 43,075,558 | 23.822 ms | 12.282 ms |
| 10 | seeded generic | 3,486,871,313 | 71.564 ms | 78.702 ms |
| 10 | depressed | 3,487,083,535 | 98.189 ms | 231.603 ms |
| 11 | seeded generic | 31,381,886,296 | 1,782.939 ms | 1,529.190 ms |
| 11 | depressed | 31,381,725,187 | 395.685 ms | 710.725 ms |

| Degree | Quartic input | Count | Degree-four table | Zech GCD |
| ---: | --- | ---: | ---: | ---: |
| 8 | seeded generic | 43,053,149 | 21.076 ms | 71.283 ms |
| 8 | structured | 43,189,784 | 12.955 ms | 57.835 ms |

The q8 cubic convenience refresh returned 43,095,241 with an empty quartic
slot and a 24.6495 ms median end-to-end time. The separate cubic table
setup took 0.016 s and its measured arrays account for 27,284 bytes.

A clean setup-only pass recorded q8 table setup at 5.759 s for the trace cubic
table, 4.689 s for the Zech table, 316.597 s for the degree-four table, and
0.279 s for the quartic GCD Zech table. The measured arrays account for
43,100,245 bytes in the degree-four table and 39,585 bytes in the Zech table.
The cubic Zech and quartic GCD setup entries use the same constructor at
different points in the setup run, so first-use compilation can contribute
differently to their times.

Two profiling windows fell within the q8 table setup work. The q8 matched
rows use setup times and storage from a separate setup run without profiling.
A third window fell in the q11 depressed-cubic ztrace case. That row uses the
setup and three count samples from a separate run without profiling. All other
matched count samples come from the full matched run. Compare
the q11 depressed-cubic methods as measurements from different fresh
invocations with the same inputs and dependency versions.

| Measurement retained | Git HEAD at launch | Benchmark script | Raw evidence log |
| --- | --- | --- | --- |
| Other matched count samples and table setups | `3b2786349d1480eb4013c1eaa90b7e5d4549ff8b` | Original | `metal-bench-commit-A.log` |
| q8 matched table setups | `3b2786349d1480eb4013c1eaa90b7e5d4549ff8b` | Filtered harness from the working tree | `metal-bench-commit-A-clean-setup.log` |
| q11 depressed-cubic ztrace count and setup | `dfe38b45be0dc1d8148a43abaf387d3da9a16a1c` | Committed filtered harness | `metal-bench-commit-A-refresh-q11-depressed.log` |
| q8 cubic convenience count and setup | `695cf8feff79072eff1ae1e4af12bcbef24e3cc1` | Committed filtered harness | `q8-convenience-refresh.log` |

The two historical launches with the filtered harness used identical script
bytes. The retained evidence includes the original CSVs, both scripts, and the
test Project and Manifest used for all three historical runs. The CSV records
the Git HEAD for the count run in `source_commit`, the count harness in
`benchmark_script_sha256` and the setup harness in `table_setup_script_sha256`.
The three historical runs share the same package and extension digest, test
project digest, and manifest digest recorded in each row. They used Julia's
default system image.

The convenience refresh used the current locked test environment and Julia's
default system image. This environment adds the local test precompile helper
to the 253 entries in the historical manifest. The targeted run paired the
`q8:seeded-generic-cubic:ztrace` selector with
`q8:seeded-generic-cubic:convenience` so the harness reached the convenience
measurement after its count agreement check. The matched CSV retains all 16
historical rows with their original measurement identities.

At q10 the counts exceed `typemax(Int32)`; at q11 they exceed
`typemax(UInt32)` and remain within `Int64`. The routine correctness suite uses
independently sourced stored fixtures and analytic expectations. It does not
run a CPU point-count oracle or regenerate fixtures.

## Prepared Metal batches

Run the synchronized scalar-versus-batch comparison in the locked test
environment.

```sh
julia --startup-file=no --project=test benchmarks/metal_batch.jl
```

Pass any of `2 8 10 11` as positional arguments to select degrees. The script
reports the exact source, script, environment and device, and emits CSV
records with separate `SETUP` and `COUNT` rows. Setup includes table
construction and transfer. The first setup may include compilation. Each
count sample starts and finishes with a Metal synchronization. Scalar samples
time the complete ordered list through the prepared scalar dispatcher, using
the same method tables as the batch. Batch samples include polynomial packing,
launch, device reduction and result transfer. Samples report elapsed seconds,
seconds per surface, and surfaces per second after warmup and equality checks.
The degree-8 `scalar_with_setup` rows repeat the one-shot scalar convenience
call with setup included.

Degree 8 reuses the matched seeded and structured quartics and the matched
seeded and depressed cubics. It measures singletons and alternating inputs up
to 32 surfaces, including different chunk sizes at a fixed batch length.
The paired cubic cases alternate the order of the two prepared methods to
measure selector performance across mixed and single-shape batches.
Degree 2 measures 64 interleaved cubic and quartic inputs, degree 10 compares
the cubic methods on singletons and small batches, and degree 11 checks
matched singletons and pairs with held-out shapes. Use the measurements as
a guide for these inputs and device. Setup cost and the choice of methods for
other polynomials can differ.
