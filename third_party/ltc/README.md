# GGX LTC lookup data

The 64 x 64 numerical fit is from
[selfshadow/ltc_code](https://github.com/selfshadow/ltc_code/tree/31e5e96b54f98f33098f8503003119ba2231a1c6),
`fit/results/ltc.js`, at commit `31e5e96b54f98f33098f8503003119ba2231a1c6`.
Its permissive license and attribution requirements are retained in `LICENSE`.

Reference: Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt,
*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*,
ACM Transactions on Graphics (SIGGRAPH 2016), 35(4).
[Project and paper](https://eheitzresearch.wordpress.com/415-2/).

Only six coefficients per sample are compiled into ARC; no upstream executable
code, runtime library, network access or fitting step is required. The header
occupies 96 KiB in the binary. ARC retains roughness / sqrt(1 - NdotV) coordinates
and repacks the sparse inverse matrix to row order. Magnitude and Fresnel-weighted
magnitude are independent coefficients, combined as `F0 * magnitude + (1-F0) * fresnel`.

To reproduce the header, obtain that pinned source and run
`py -3 third_party/ltc/import_table.py <path-to-ltc.js>` from the repository root.
The importer verifies its source hash. Build and test commands never update it.
