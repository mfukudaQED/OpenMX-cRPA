# One-band La2CuO4 convergence and performance benchmark

Reproduces [Issue #1](https://github.com/mfukudaQED/OpenMX-cRPA/issues/1) and [Issue #2](https://github.com/mfukudaQED/OpenMX-cRPA/issues/2). PBE, nonmagnetic, 300 K, 130 KS bands, one Cu–O antibonding CWF, 5³ k/q mesh, 2³ Gamma subdivision. Historical SCF mixing, CWF and basis settings are preserved for reproduction.

| Sidecar | Bare / dielectric (Ry) | Fourier.Grid | Lmax | R count | Diagnostic |
|---|---:|---|---:|---:|---|
| A1_coarse_L8.in | 10 / 10 | 96 20 40 | 8 | 250 | overlap |
| A2_fine_L8.in | 10 / 10 | 96 48 96 | 8 | 250 | overlap |
| A3_fine_L16.in | 10 / 10 | 96 48 96 | 16 | 250 | overlap |
| B1_highG.in | 81 / 10 | 96 20 40 | 8 | 27 | detailed timing |

Copy input.dat and one sidecar as crpa.in into a fresh run directory, provide DFT_DATA19 and run a compatible executable with four q groups. The benchmark used four nodes, 32 MPI ranks × 16 OpenMP threads; match the allocation and follow local site rules. For ohtaka use srun --mpi=pmi2 and matching -nt 16. Do not submit without the required allocation.

The earlier four cases completed successfully. Screened U/V1/U−V1 in eV: A1 1.308637/0.342957/0.965680; A2 1.530452/0.422238/1.108214; A3 1.554620/0.419901/1.134719. V1 averages ±(1,0,1), ±(0,1,1). The fine-grid Lmax increase shifts U−V1 by 26.505 meV. The issue's PW comparison excludes Gamma; these results include the Gamma contribution. Whole-matrix overlap RMS 0.0128191 → 0.000172441 on angular refinement. The check is K=0, not a finite-K convergence proof.

F2 B1: screened U=1.928869146720 eV; V1=0.342293919010 eV; high-G time sum 2219.047 s and OpenMX max-rank computation time 1025.895 s. See [Release Notes](../../../RELEASE_NOTES.md) for exact comparison definitions and limitations. The 10 Ry dielectric approximation and coarse quadrature are reproduction conditions, not converged defaults.
