#!/bin/bash
#SBATCH --job-name=omx-crpa
#SBATCH --partition=i8cpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Override partition/nodes/tasks/time at sbatch for a production allocation.
# Arguments: absolute executable path and freshly prepared run directory.
set -Eeuo pipefail
[[ $# == 2 ]]
: "${SLURM_JOB_ID:?Slurm allocation required}"
BIN="$(realpath -- "$1")"
RUN="$(cd -- "$2" && pwd -P)"
[[ -x "$BIN" && -f "$RUN/SrVO3_t2g.dat" && -f "$RUN/crpa.in" ]]
cd "$RUN"
# Do not reuse a prior calculation directory.
[[ ! -e openmx.log && ! -e SrVO3_t2g.crpa.U ]]
mkdir -p -- "$RUN/tmp"
export TMPDIR="$RUN/tmp" TMP="$RUN/tmp" TEMP="$RUN/tmp"
source /usr/share/Modules/init/bash
module purge
module load oneapi_compiler/2023.0.0 oneapi_mkl/2023.0.0 oneapi_mpi/2023.0.0
export I_MPI_COLL_EXTERNAL=no I_MPI_FABRICS=shm:ofi FI_PROVIDER=psm3
export UCX_TLS='self,sm,ud'
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
unset MKL_NUM_THREADS
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_STACKSIZE=256M
srun --mpi=pmi2 --cpu-bind=cores --ntasks="$SLURM_NTASKS" --cpus-per-task="$OMP_NUM_THREADS" "$BIN" SrVO3_t2g.dat -nt "$OMP_NUM_THREADS" > openmx.log 2>&1
grep -qx '# CRPA_COMPLETE' SrVO3_t2g.crpa.U
