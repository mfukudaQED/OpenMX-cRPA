#ifndef CRPA_CWF_CAPTURE_H
#define CRPA_CWF_CAPTURE_H
#include "CRPA_Native.h"

/* OpenMX block-cyclic local matrix (source process row/column zero).
   Local element i,j is data[i+j*ld]; rows/cols exclude padding. */
typedef struct {
  const dcomplex *data;
  int rows,cols,ld,mb,nb,prow,pcol,nprow,npcol;
} CRPA_LocalMatrix;

/* Full state views; production shares large coefficient arrays per node.
   Only the owning k-world writes a given k's disjoint matrix blocks. */
typedef struct {
  int nk,nao,nb,nw,failed,finished;
  double kbt,mu; /* same converged Fermi function for primary/auxiliary meshes */
  CRPA_State *state;
  dcomplex *C,*A;
  double *E,*f,*df,*d,*kcoord;
  int *owners,*seen,*expected;
  int shared,node_rank;
  MPI_Comm node,leaders;
  MPI_Win coeff_win;
  struct CRPA_Spatial *generated; /* Owned by capture; NULL for original states. */
} CRPA_Capture;

int CRPA_CaptureAlloc(int nk,int nao,int nb,int nw,CRPA_Capture *cap);
/* Collective production allocator. All ranks must free collectively. */
int CRPA_CaptureAllocShared(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *cap);
void CRPA_CaptureFree(CRPA_Capture *cap);
/* Noncollective call for each actual k point on each owning world rank.
   C = EVs_PAO, A = WFs[sp], U = Hs after polar decomposition.
   Only the world leader supplies E (zero-based Ha) and k.
   All ranks may pass k for convenience. Weight must be 1/nk:
   reduced meshes must first be expanded in the correct gauge. */
int CRPA_CaptureK(CRPA_Capture *cap,int ik,int leader,const double k[3],
                 const double *E,double weight,CRPA_LocalMatrix C,
                 CRPA_LocalMatrix A,CRPA_LocalMatrix U);
/* Full tensor grid: k_i=origin_i+j_i/dims_i modulo reciprocal lattice.
   For the scalar real OpenMX Hamiltonian and real guiding orbitals,
   multiplicity=2 reconstructs the missing -k by complex conjugation.
   Use only with the actual time-reversal-only OpenMX mesh; no spatial
   symmetry, arbitrary symmetry weights, or non-real guides. */
int CRPA_CaptureMeshK(CRPA_Capture *cap,const int dims[3],const double origin[3],
                 int leader,const double k[3],const double *E,int multiplicity,
                 CRPA_LocalMatrix C,CRPA_LocalMatrix A,CRPA_LocalMatrix U);
int CRPA_CaptureKQ(const int dims[3],const int qstep[3],int *map);

/* Called collectively on the parent after all CWF k-loops.
   Occupations use the same ChemP and Beta as OpenMX.
   Does not decide how the target weights are used for mixed bands. */
int CRPA_CaptureFinish(MPI_Comm comm,CRPA_Capture *cap,double mu,double beta);
/* Explicit full-band, scalar, symmorphic covariant capture. H/S elements
   use the same directed AO/R order and Ha units as the OpenMX Bloch sum. */
typedef struct {int mu,nu,R[3];double h,s;} CRPA_HSElement;
void CRPA_SpatialRelease(struct CRPA_Spatial *p);
#ifdef CRPA_OPENMX
int CRPA_CovariantMesh(MPI_Comm comm,int root,int nao,int nw,const int dims[3],
     const double origin[3],const CRPA_AO *ao,const double a[3][3],const double b[3][3],
     int n,const CRPA_HSElement *hs,const dcomplex *guide,int nphi,
     double mu,double beta,double (*weight)(void *,int,double),void *ctx,CRPA_Capture *cap);
int CRPA_OpenMXCapturedQ(MPI_Comm comm,CRPA_Options opt,const CRPA_Capture *cap,
                 const int dims[3],const int qstep[3],const int *MP,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened);
int CRPA_OpenMXCapturedMesh(MPI_Comm comm,CRPA_Options opt,const CRPA_Capture *cap,
                 const int dims[3],int nq,const int (*qstep)[3],const double *qweight,
                 int nR,const int (*R)[3],int ngroups,size_t cache_bytes,const int *MP,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened);
int CRPA_OpenMXCapturedBZ(MPI_Comm comm,CRPA_Options opt,
                 const CRPA_GammaPlan *plan,const CRPA_Capture *main,
                 const CRPA_Capture *aux,const int *MP,
                 int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened);
#endif
#endif
