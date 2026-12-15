#!/bin/bash
#SBATCH --job-name=omx-crpa-build
#SBATCH --partition=i8cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Submit from a user-owned directory with: sbatch SCRIPT ROOT UPSTREAM NEW_BUILD
set -Eeuo pipefail
[[ $# == 3 ]]
: "${SLURM_JOB_ID:?Slurm allocation required}"
ROOT="$(cd -- "$1" && pwd -P)"
source /usr/share/Modules/init/bash
module purge
module load oneapi_compiler/2023.0.0 oneapi_mkl/2023.0.0 oneapi_mpi/2023.0.0
export I_MPI_COLL_EXTERNAL=no I_MPI_FABRICS=shm:ofi FI_PROVIDER=psm3
export UCX_TLS='self,sm,ud'
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
unset MKL_NUM_THREADS
bash "$ROOT/scripts/build.sh" "$2" "$3"
