---
name: openmx-crpa-ohtaka
description: Prepare, build and run native OpenMX cRPA on ISSP System B (ohtaka), using the demonstrated Intel oneAPI 2023.0.0 MPI/MKL stack and Slurm. Use for user-authorized source preparation, compilation, ordinary cRPA execution and concise result checks.
---

# OpenMX-cRPA on ohtaka

## Scope and rules

Read applicable AGENTS.md and site rules before acting. Stay in the user's authorized project and user-owned paths. Do not submit, cancel, modify jobs, publish, or change shared configuration without user authorization. Use the current site partition/point/quota information (pstat, point, chquota, squeue). Do not assume old partition limits are current. Use Slurm allocations for make (including dry run), tests and physical calculations; login nodes only for lightweight file preparation. Never use mpiexec/mpirun on ohtaka. Do not request --mem-per-cpu in sbatch. Use user-owned per-run tmp, not shared /tmp. Preserve successful binaries and key outputs in persistent home/home2; /work is purgeable scratch.

The validated build/runtime stack is oneapi_compiler/2023.0.0, oneapi_mkl/2023.0.0, oneapi_mpi/2023.0.0; classic mpiicc/mpiifort, MKL LP64 Intel MPI BLACS, parallel MKL. CPU baseline is 128 cores/node (32 MPI ×4 OMP). Match `-nt` to OMP_NUM_THREADS and the allocation. Leave MKL_NUM_THREADS unset for normal runs, unless a controlled benchmark explicitly requires otherwise. Use OMP_DYNAMIC=FALSE, OMP_MAX_ACTIVE_LEVELS=1, OMP_PLACES=cores, OMP_PROC_BIND=close, OMP_STACKSIZE=256M. MPI environment is in the supplied Slurm templates.

## Workflow

Set these paths to your own authorized locations, not another user's directory:
```bash
export CRPA_ROOT="$HOME/software/OpenMX-cRPA"
export OPENMX_SOURCE="$HOME/software/openmx4.0.1/source"
export DFT_DATA="$HOME/software/openmx4.0/DFT_DATA19"
export WORK_ROOT="/work/YOUR_GROUP/YOUR_USER/crpa"
export BUILD_ROOT="$WORK_ROOT/build-openmx-crpa-01"
mkdir -p "$WORK_ROOT/logs"
cd "$WORK_ROOT"
```
Replace YOUR_GROUP and YOUR_USER with the actual assigned path before running. Review [installation](../../docs/INSTALL.md) and [usage](../../docs/USAGE.md). Use the supplied build script for a fresh installation. The consolidated recipe completed a fresh build from official OpenMX 4.0 CPU plus patch 4.0.1 on 2 December 2026. The supplied light example then completed using official DFT_DATA19 and the resulting executable. Use an upstream copy with the official patch applied; preserve original archives and notices. If a matching previously built executable is available, skip rebuild.

Submit the build job after the user approves the resource allocation:
```bash
sbatch --output="$WORK_ROOT/logs/%x-%j.out" --error="$WORK_ROOT/logs/%x-%j.err" \
  "$CRPA_ROOT/scripts/build_ohtaka.sbatch" "$CRPA_ROOT" "$OPENMX_SOURCE" "$BUILD_ROOT"
```
Check build.log/ldd.log, exit status and executable. The earlier public revision demonstrated a serial clean build of about 375 s by the log interval; the v0.2.0 source has incremental build/B1 execution evidence, not a new clean-build timing; the 30-minute i8cpu limit is not a guarantee of finishing on another system. Preserve a successfully built ELF and the corresponding source revision/build logs. Before any run set OPENMX_BIN to that executable. For lightweight SrVO3:
```bash
export OPENMX_BIN="$BUILD_ROOT/native/openmx-derived/source/openmx"
export RUN="$WORK_ROOT/srvo3-light-01"
bash "$CRPA_ROOT/scripts/prepare_srvo3.sh" "$DFT_DATA" "$RUN" light
sbatch --output="$WORK_ROOT/logs/%x-%j.out" --error="$WORK_ROOT/logs/%x-%j.err" \
  "$CRPA_ROOT/scripts/run_ohtaka.sbatch" "$OPENMX_BIN" "$RUN"
```
For an approved production calculation use a separate run directory:
```bash
export RUN="$WORK_ROOT/srvo3-80ry-01"
bash "$CRPA_ROOT/scripts/prepare_srvo3.sh" "$DFT_DATA" "$RUN" production
sbatch --partition=F16cpu --nodes=8 --ntasks=256 --ntasks-per-node=32 \
  --cpus-per-task=4 --time=24:00:00 \
  --output="$WORK_ROOT/logs/%x-%j.out" --error="$WORK_ROOT/logs/%x-%j.err" \
  "$CRPA_ROOT/scripts/run_ohtaka.sbatch" "$OPENMX_BIN" "$RUN"
```
Only execute the approved submission. The production template uses 13³ main, 52³ auxiliary, 80 Ry, Lmax8, 70 KS bands, three t2g CWFs, covariant, qgroups8. The lightweight template uses 7³/28³/5 Ry/Fourier grid24/8/16/Lmax4/qgroups1. These resource allocations are demonstrated examples, not universally optimal. The script uses `srun --mpi=pmi2 --cpu-bind=cores`; do not launch nested MPI jobs.

## Minimal result check

Use squeue -j JOBID or scontrol show job JOBID and sacct -j JOBID when available. A purged job ID is not by itself evidence of failure or success. Inspect openmx.log and stderr. For the supplied uncontracted periodic band example, confirm dUele < scf.criterion and the square of the printed NormRD < 10 × scf.criterion (the printed value is the square root of the absolute internal residual). Check successful program termination and final # CRPA_COMPLETE. Other solver modes can use different convergence rules. For the sample expect 324 data rows (3^4 orbital indices, four R, one frequency). The successful clean-built example completed in about 114.49 s maximum-rank OpenMX time (cRPA 53.66 s), 33 SCF iterations, 20/20 representative q points, with all 324 finite complex entries. These timings are one observed run, not an acceptance threshold. Inspect actual symmetry, dielectric basis, q representatives, and memory/phase timings only as needed. Save input, output tensor, relevant logs and ELF/revision to a new persistent directory; do not overwrite past results. Use the lightweight example to confirm installation. Converge physical parameters for the target material; the example does not establish dynamic accuracy or portability to other compiler stacks.

For reduced static screening, set CRPA.Dielectric.Cutoff.Ry in a fresh production crpa.in to a positive value no greater than the Coulomb cutoff. Omit it for the full reference. Do not assume a material-independent cutoff. See [method](../../docs/METHOD.md).

For v0.2.0 build from the released source in a new directory and avoid old-layout objects. For ordinary SOC use full q and numerical TR projection off. For the one-band high-G benchmark, match the four-node 32 MPI × 16 OpenMP allocation and four q groups only when appropriate and approved. Use the [examples index](../../native/examples/README.md) and [Release Notes](../../RELEASE_NOTES.md) for the extended modes and actual benchmark scope.
