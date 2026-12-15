# OpenMX-cRPA

**Native constrained random-phase approximation for OpenMX**

OpenMX-cRPA calculates effective electron–electron interactions in localized orbital models directly from OpenMX electronic structure calculations. It combines the pseudo-atomic orbital (PAO) basis with closest Wannier functions (CWFs) to evaluate bare and partially screened Coulomb interaction tensors without exporting plane-wave wavefunctions or invoking an external Wannier or cRPA solver.

| | |
|---|---|
| Version | 0.2.0 |
| OpenMX | CPU 4.0 with patch 4.0.1 |
| Platform | Linux x86-64 (AVX2), Intel oneAPI 2023.0.0 |
| Parallelism | MPI + OpenMP, Intel MKL |
| Author | Masahiro Fukuda |

## Features

- Native PAO-based transition densities and reciprocal-space Coulomb integrals.
- CWF-based correlated subspaces, including real linear combinations of atomic orbitals and transition-metal t2g guides.
- Weighted cRPA with finite-temperature occupations and periodic Gamma-cell integration.
- Crystal symmetry reduction, distributed q-point parallelism, and local or distributed Gram matrix accumulation.
- Independent Coulomb and dielectric energy cutoffs for static screening, retaining the full bare Coulomb interaction.
- Complex four-index interaction tensors for onsite U, interorbital U', exchange J, intercell V, and other matrix elements.
- Periodic and isolated static/dynamic RPA and weighted cRPA for scalar, collinear and noncollinear (including SOC) states in supported combinations.
- AO, HO, MO and explicit complex NC guides; independent correlated CWF column selection and optional energy mask.
- Selected tensor elements and Hubbard, onsite and distance presets.
- Optional PAO overlap and high-G timing diagnostics; exact stencil-blocked FP64 Fourier Fill acceleration.

## Installation

Download the CPU version of [OpenMX](https://www.openmx-square.org/download.html), patch 4.0.1, and DFT_DATA19. Apply the official patch to a separate source copy. OpenMX-cRPA requires classic Intel C/Fortran compilers, Intel MPI, parallel MKL (LP64), Python 3.6 or later, and GNU make.

From the OpenMX-cRPA directory, with the required compiler and library environment loaded:

```bash
export CRPA_ROOT="$PWD"
export OPENMX_SOURCE="$HOME/software/openmx4.0.1/source"
export BUILD_ROOT="$HOME/builds/openmx-crpa-01"
mkdir -p "$(dirname "$BUILD_ROOT")"
bash scripts/build.sh "$OPENMX_SOURCE" "$BUILD_ROOT"
export OPENMX_BIN="$BUILD_ROOT/native/openmx-derived/source/openmx"
```

Adjust the paths to your installation. The build script integrates the extension into a new build directory without modifying the original OpenMX source. See [Installation](docs/INSTALL.md) for dependencies, platform requirements and troubleshooting. On ISSP ohtaka, use the [Slurm build procedure](skills/openmx-crpa-ohtaka/SKILL.md) on an allocated compute node instead.

## Quick start: SrVO3

Prepare the lightweight cubic SrVO3 example using your OpenMX DFT_DATA19 database:

```bash
export DFT_DATA="$HOME/software/openmx4.0/DFT_DATA19"
export RUN_DIR="$HOME/calculations/srvo3-crpa-01"
mkdir -p "$(dirname "$RUN_DIR")"
bash "$CRPA_ROOT/scripts/prepare_srvo3.sh" "$DFT_DATA" "$RUN_DIR" light
cd "$RUN_DIR"
export OMP_NUM_THREADS=4
unset MKL_NUM_THREADS
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_STACKSIZE=256M
export TMPDIR="$RUN_DIR/tmp" TMP="$RUN_DIR/tmp" TEMP="$RUN_DIR/tmp"
mpiexec -n 32 "$OPENMX_BIN" SrVO3_t2g.dat -nt 4 > openmx.log 2>&1
```

This launcher example assumes a compatible MPI environment and 128 allocated CPU cores. Use the scheduler-specific launcher on HPC systems; for ohtaka see the [Slurm guide](skills/openmx-crpa-ohtaka/SKILL.md).

The calculation uses three V t2g CWFs, a 7³ main mesh, a 28³ auxiliary mesh, and a 5 Ry Coulomb cutoff. The output `SrVO3_t2g.crpa.U` contains 324 complex tensor entries. Check normal termination in `openmx.log` and the final `# CRPA_COMPLETE` marker.

Use the light example to learn the workflow; increase numerical cutoffs and meshes for quantitative material calculations. The supplied `production` input is an 80 Ry example.

## Sample inputs

The [material examples](native/examples/materials/README.md) provide static cRPA input files for three materials, with a choice of dielectric cutoffs at fixed Coulomb cutoff.

| Material | OpenMX input (.dat) | cRPA inputs (dielectric cutoff in Ry) |
|---|---|---|
| SrVO3 | [SrVO3_t2g.dat](native/examples/SrVO3_t2g_reciprocal/SrVO3_t2g.dat) | [5](native/examples/materials/SrVO3/eps05/crpa.in), [10](native/examples/materials/SrVO3/eps10/crpa.in), [20](native/examples/materials/SrVO3/eps20/crpa.in), [40](native/examples/materials/SrVO3/eps40/crpa.in), [80](native/examples/materials/SrVO3/eps80/crpa.in) |
| GaAs | [input.dat](native/examples/materials/GaAs/input.dat) | [10](native/examples/materials/GaAs/eps10/crpa.in), [20](native/examples/materials/GaAs/eps20/crpa.in), [40](native/examples/materials/GaAs/eps40/crpa.in), [80](native/examples/materials/GaAs/eps80/crpa.in) |
| La2CuO4 | [input.dat](native/examples/materials/La2CuO4/input.dat) | [3](native/examples/materials/La2CuO4/eps03/crpa.in), [5](native/examples/materials/La2CuO4/eps05/crpa.in), [10](native/examples/materials/La2CuO4/eps10/crpa.in), [20](native/examples/materials/La2CuO4/eps20/crpa.in), [40](native/examples/materials/La2CuO4/eps40/crpa.in), [81](native/examples/materials/La2CuO4/eps81/crpa.in) |

Copy the selected OpenMX input and one cRPA input (named crpa.in) into a new run directory and provide the matching DFT_DATA19 files. See the [example instructions](native/examples/materials/README.md). For an inexpensive installation check, use the lightweight SrVO3 quick start above.

## Input and output

Enable CWF and cRPA in the OpenMX input:

```text
CWF.Calc on
CWF.Guiding.Orbitals AO
CRPA.Calc on
CRPA.Input crpa.in
```

The accompanying `crpa.in` specifies the correlated subspace treatment, q mesh, Coulomb integrals, frequencies, symmetry and lattice translations. It must also contain `CRPA.Calc on`. The [input reference](docs/USAGE.md) describes the full input format.

For static reciprocal direct screening, the optional `CRPA.Dielectric.Cutoff.Ry` reduces the screening basis without reducing the bare Coulomb basis. Omit this keyword for full-basis screening. Converge both cutoffs for the material and chosen CWF subspace.

## Computational scope

| Example | Correlated subspace |
|---|---|
| SrVO3 | Three V t2g CWFs |
| GaAs | Eight Ga/As s and p guides |
| La2CuO4 | Five Cu d guides |

Static calculations have completed for all three systems. The preceding public revision demonstrated a fresh build from official OpenMX 4.0.1 and the supplied SrVO3 light calculation with the documented Intel toolchain on a 128-core CPU node. The serial build took approximately 375 s; the example took 114.49 s of maximum-rank OpenMX time, including 53.66 s for cRPA. These are illustrative single-run timings, not performance guarantees or converged material parameters.

The established static material examples are supplemented by successful lightweight periodic CL/NC/SOC, isolated closed/open-shell, dynamic, selected-output and target-subspace examples. These demonstrate specific supported combinations, not convergence or general accuracy for arbitrary materials. F2 was built incrementally and demonstrated on the one-band La2CuO4 B1 case; earlier examples were not rerun on this exact executable. Use uncontracted PAOs and converged NOMD electronic states. For ordinary SOC use full q with symmetry none and numerical TR projection off. GPU execution and other compiler stacks remain unqualified. See [Method and limitations](docs/METHOD.md) and [extended examples](native/examples/README.md).

## v0.2.0 performance and numerical diagnostics

The one-band La2CuO4 benchmark retains the 81 Ry bare cutoff and 10 Ry dielectric cutoff (four nodes, 32 MPI × 16 OpenMP, four q groups).

| Timing metric (s) | Original Issue #2 | F2 | Speedup |
|---|---:|---:|---:|
| High-G time sum | 24285.876 | 2219.047 | 10.94x |
| q processing time sum | 26245.811 | 3623.510 | 7.24x |
| Overall time | 6857 | 1025.895 | ~6.68x |

The original overall time is wall time; F2 is OpenMX maximum-rank computation time. The overall ratio is approximate. Summed q times are not wall time; node allocations differed. Relative to the reproduced H1 baseline, the maximum absolute screened difference over 27 complex elements is 1.70e-12 eV. The [one-band example](native/examples/M6a_La2CuO4_oneband/README.md) addresses Issue #1 convergence and Issue #2 performance, with opt-in `CRPA.Coulomb.OverlapCheck` and `CRPA.Timing.Detailed`. The chosen cutoffs and quadrature are not universal convergence parameters. See [Release Notes](RELEASE_NOTES.md).

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/INSTALL.md) | Dependencies, build commands and troubleshooting |
| [Usage](docs/USAGE.md) | Input parameters, orbitals, output format and convergence |
| [Method](docs/METHOD.md) | Screening equations and numerical approximations |
| [Quick Start](docs/QUICKSTART.md) | Step-by-step installation and first calculation |
| [Japanese Quick Start (日本語)](docs/QUICKSTART.ja.md) | Japanese-language introduction |
| [ohtaka SKILL](skills/openmx-crpa-ohtaka/SKILL.md) | Slurm workflow for users and AI agents |

## Citation

If you use OpenMX-cRPA in research, cite the software (Masahiro Fukuda, OpenMX-cRPA, version 0.2.0; see [CITATION.cff](CITATION.cff)) and the relevant OpenMX, CWF and cRPA literature.

## AI-assisted development

OpenMX-cRPA was developed with the assistance of OpenAI ChatGPT (GPT-6.2), under the scientific direction of Masahiro Fukuda. AI assistance included software implementation, debugging, numerical verification workflows, and documentation.

## License and acknowledgments

Copyright (C) 2026 Masahiro Fukuda for the original contributions for which the author holds the necessary rights. These contributions are licensed under GPL-3.0-or-later; see [LICENSE](LICENSE). OpenMX and other third-party material retain their applicable licenses and copyright notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

OpenMX-cRPA builds upon OpenMX and its CWF implementation. The OpenMX distribution, PAO/VPS database and compiled executable are obtained or built separately.
