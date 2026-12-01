# Stored point-count fixtures

`point_counts.toml` is the immutable input corpus for the fast correctness
gate. Each polynomial is represented by terms of the form
`[coefficient, w_exponent, x_exponent, y_exponent, z_exponent]` over the
specified characteristic. The test builds only the listed small GPU cases and
compares their results with the stored `Int64` values; it never computes a CPU
point-count oracle or regenerates the file.

The two nontrivial surfaces use values already present in
`sampled_surfaces_h1_pointcounts.txt`. That file was introduced in commit
`e94e0994daf4b63bd371ffade20df2a6cdc6900a`; its historical test comment says
the counts were computed with DeRham.jl. Fixture `derham-cubic-row17-q2` copies
the second value from row 17, and `derham-quartic-row3-q2` copies the second
value from row 3. The recorded SHA-256 identifies the exact source corpus.
Their independent-validation status is inherited from that DeRham-derived
corpus; this task does not rerun DeRham or bless PointCounting output as an
expected value.

The remaining fixtures have direct projective derivations. A coordinate plane
over a field of size `Q` has `Q^2 + Q + 1` points. The union of `w = 0` and
`z = 0` has `2(Q^2 + Q + 1) - (Q + 1)` points because the planes meet in a
projective line. The degree-10 and degree-11 plane values exercise Int32 and
UInt32 width boundaries as host arithmetic in the default suite; actual large
GPU counts are opt-in.

Do not update expected values by running PointCounting. A correction needs a
new independently sourced value or a reviewed analytic derivation, plus updated
source provenance here and in the TOML record.
