# OpenMX-cRPA Quick Start

[日本語版 (Japanese)](QUICKSTART.ja.md)

OpenMX-cRPA integrates the constrained random-phase approximation into the CPU version of OpenMX. Static calculations have completed for SrVO3, GaAs and La2CuO4. No external plane-wave wavefunction conversion, RESPACK or Wannier90 execution is required. The previous public revision demonstrated a clean build from official OpenMX 4.0 with patch 4.0.1 and the lightweight SrVO3 calculation. The current source has successful incremental build and La2CuO4 F2 benchmark evidence; a fresh clean build of the publication package has not been performed.

The SrVO3 example is periodic nonmagnetic scalar with SOC off, uncontracted PAOs, a Gamma-centered mesh and static reciprocal direct screening. Version 0.2.0 adds tested functionality examples for periodic magnetic/SOC, isolated and dynamic response, selected output and target subspaces. See [Usage](USAGE.md) and [extended examples](../native/examples/README.md). Original author-owned contributions are licensed under GPL-3.0-or-later; see [third-party notices](../THIRD_PARTY_NOTICES.md).

## 1. Build on Linux

Obtain OpenMX CPU 4.0, patch 4.0.1 and DFT_DATA19 from the [official distribution](https://www.openmx-square.org/download.html). Apply the official patch to a separate source copy. Preserve the original source.

Load a compatible C/Fortran compiler, MPI and MKL environment. The demonstrated toolchain is Intel oneAPI 2023.0.0 (classic compilers, Intel MPI, parallel MKL LP64). The build requires Python 3.6+, GNU make, and the compatible ScaLAPACK/BLACS and FFTW interfaces provided by MKL. GCC/Open MPI and newer oneAPI compiler combinations have not been tested. See [Installation](INSTALL.md).

From the OpenMX-cRPA directory:

```bash
export CRPA_ROOT="$PWD"
export OPENMX_SOURCE="$HOME/software/openmx4.0.1/source"
export BUILD_ROOT="$HOME/builds/openmx-crpa-01"
mkdir -p "$(dirname "$BUILD_ROOT")"
bash scripts/build.sh "$OPENMX_SOURCE" "$BUILD_ROOT"
export OPENMX_BIN="$BUILD_ROOT/native/openmx-derived/source/openmx"
```

Adjust these paths to your installation. The build root must not already exist. The script applies the integration and symmetry patches in an independent build tree.

## 2. Run the SrVO3 example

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

This launcher example assumes a compatible MPI installation outside Slurm and 128 available CPU cores. Match ranks and threads to the allocation. On HPC systems, use the site-specific scheduler and launcher; do not run the calculation on a login node.

Check the program exit status, SCF convergence, normal termination in openmx.log, and the final marker `# CRPA_COMPLETE` in SrVO3_t2g.crpa.U. With three CWFs, four lattice translations and one frequency, the expected number of complex entries is 3^4 × 4 = 324. All entries were successfully produced in the demonstrated light calculation. The kind column identifies U, Uprime, J and V. See [Usage](USAGE.md) for the input keywords, output columns and convergence checks.

## 3. ISSP ohtaka (Slurm)

Use the [ohtaka workflow](../skills/openmx-crpa-ohtaka/SKILL.md) for module settings, Slurm scripts, MPI launch and persistent storage. Build and run in allocated compute nodes, use `srun --mpi=pmi2` and always match OpenMX `-nt` to the number of OpenMP threads.

The first light example uses i8cpu, one node, 32 MPI ranks × 4 OpenMP threads and a 30-minute limit. The 80 Ry production example uses F16cpu, eight nodes, 256 MPI ranks × 4 OpenMP threads and a 24-hour limit. Check current partition rules and available allocation points before submission. Use fresh run directories and user-owned temporary storage, not shared /tmp.

## 4. Input and scientific considerations

Enable CRPA.Calc in both the OpenMX .dat file and crpa.in. In the OpenMX input, set CRPA.Input to crpa.in and enable CWF.Calc. The supplied example forms V dxy, dxz and dyz guides from two radial shells using real coefficients. See [Usage](USAGE.md) for general linear combinations of atomic orbitals on the same atom.

Match the main k mesh to CRPA.Qgrid and use positive even values for CRPA.Qzero.Split. Select explicit covariant symmetry only when appropriate for the structure and correlated subspace, and inspect the actual accepted operations in the log.

Use CRPA.Dielectric.Cutoff.Ry to select the screening basis. Omission retains full-basis screening. A reduced cutoff must be positive, no greater than the Coulomb cutoff, and is supported only for static reciprocal direct calculations. Converge the relevant complex interaction tensor for each material. Preserving the bare tensor does not guarantee screening accuracy. See [Method and limitations](METHOD.md).

The light example is an inexpensive introduction to the workflow, not a converged prediction of material parameters. Dynamic response has lightweight functional examples, distinct from the static SrVO3 demonstration. Establish numerical accuracy independently for dynamic response and converge the numerical parameters for the target material.
