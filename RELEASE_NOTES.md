# OpenMX-cRPA v0.2.0

## Highlights

- Extended native periodic and isolated RPA/weighted cRPA to collinear and noncollinear states, including spin-orbit coupling, with static and complex-frequency response in the supported combinations.
- Independent selection of correlated CWF columns and an optional target energy interval, without changing the CWF construction window or truncating the KS response sum.
- Selected interaction output and Hubbard, onsite and distance presets.
- Optional PAO overlap diagnostic and a reproducible one-band La2CuO4 convergence example (Issue #1).
- Detailed high-G timing and exact FP64 Fourier-fill optimizations (Issue #2). The implementation reuses high-G workspaces, normalization factors, identical-center phases, and product-ID metadata; it groups G columns sharing the same interpolation stencil, uses SIMD-oriented arithmetic and distributes product-ID blocks across OpenMP threads.

## Issue #2 performance benchmark

One-band La2CuO4, 81 Ry bare Coulomb cutoff, 10 Ry dielectric cutoff, Fourier.Grid 96 20 40, Lmax 8, 27 translations, four nodes, 32 MPI ranks, 16 OpenMP threads/rank and four q groups.

| Quantity (s) | Original issue | H1 | F1 | F2 | Original/F2 |
|---|---:|---:|---:|---:|---:|
| High-G sum | 24285.876 | 11163.536 | 11004.732 | 2219.047 | 10.94x |
| All q processing sum | 26245.811 | 12867.626 | 12660.855 | 3623.510 | 7.24x |
| Overall time | 6857 | 3399.828 | 3362.543 | 1025.895 | ~6.68x |

High-G time decreased by 90.86%. F2 versus F1: cRPA 3317.702 to 983.684 s (3.37x), Fourier Fill root sum 8870.126 to 1891.288 s (4.69x). Relative to the reproduced H1 baseline, the maximum absolute differences over all 27 complex bare/screened elements were 9.90e-12/1.70e-12 eV. The F2 screened U, V1 and U−V1 are 1.928869146720, 0.342293919010 and 1.586575227709 eV.

The issue reports job wall time; the later runs report OpenMX maximum-rank computation time. The overall ratio is therefore approximate. Summed q times are not wall times. Runs used different compute-node allocations; the comparison does not isolate individual changes or guarantee a universal speedup. The coarse angular grid and reduced dielectric cutoff are reproduction settings, not universal convergence recommendations.

## Issue #1 convergence and diagnostics

The 10/10 Ry one-band example reproduces the reported angular-grid results: U = 1.308637 / 1.530452 eV for 96 20 40 / 96 48 96 at Lmax 8. At the fine grid and Lmax 16, U = 1.554620 eV. The whole-matrix KS overlap RMS deviation decreases from 0.0128191 to 0.000172441. Enable the optional scalar periodic reciprocal check with `CRPA.Coulomb.OverlapCheck on`. Enable high-G stage timers with `CRPA.Timing.Detailed on`. Both are off by default.

## Build, compatibility and limitations

Use the CPU OpenMX 4.0 distribution patched to 4.0.1, DFT_DATA19, and the demonstrated classic Intel oneAPI 2023.0.0 MPI/parallel MKL LP64 stack. Build in a fresh isolated directory: old objects are not ABI-compatible with all of the extended capture and input structures. The previous public version has a demonstrated official-source clean build; the current F2 source has successful incremental build and B1 calculation evidence. A new clean build of this publication package has not been performed. Earlier successful extension examples establish the corresponding functionality, not a fresh all-mode regression of F2. For ordinary SOC use full q with symmetry none and numerical TR projection off. Reduced dielectric cutoff remains restricted to static reciprocal direct response. No GPU support or new toolchain qualification is claimed.

See [README](README.md), [Installation](docs/INSTALL.md), [Method](docs/METHOD.md), [Usage](docs/USAGE.md), [examples](native/examples/README.md), and [Third-party notices](THIRD_PARTY_NOTICES.md). Source-only distribution; no upstream OpenMX/ELPA tree, PAO/VPS data or binaries are bundled.

Thanks to the reporters of [Issue #1](https://github.com/mfukudaQED/OpenMX-cRPA/issues/1) and [Issue #2](https://github.com/mfukudaQED/OpenMX-cRPA/issues/2) for their reproducible investigations.
