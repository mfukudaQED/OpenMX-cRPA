#ifndef CRPA_NATIVE_H
#define CRPA_NATIVE_H

#include <stddef.h>
#include <mpi.h>
#ifdef CRPA_OPENMX
#include <stdio.h>
/* OpenMX common header has no whole-file include guard. */
#ifndef ___dcomplex_definition___
#include "openmx_common.h"
#endif
#else
#ifndef ___dcomplex_definition___
#define ___dcomplex_definition___
typedef struct { double r,i; } dcomplex;
#endif
#endif

/* Periodic mode. Cartesian positions/lattice: bohr. k,q: fractional.
   All dense complex matrices are column-major. AO indices are zero-based
   flattened OpenMX indices; the caller owns the global atom/AO mapping. */
typedef struct {
  double tau[3],rc;
  /* Optional OpenMX angular/atom metadata for spatial symmetry. */
  int atom,species,orb,ell,radial,mag,guides;
} CRPA_AO;
typedef struct {
  int mu,nu,R[3];
  double shift[3],center[3],radius;
} CRPA_Pair;
typedef struct {
  int nao,nb,nw;
  double k[3],weight;
  const dcomplex *C,*A; /* (nspinor? nspinor:1)*nao x nb/nw */
  const double *E,*f,*df,*d; /* Ha, occupation, df/dE, target weights */
  int nspinor; /* 0: legacy scalar (g=2); 2: explicit spinor (g=1). */
  int collinear; /* 1: KS columns are ordered [up bands, down bands]. */
} CRPA_State;
/* Immutable auxiliary KS panels, indexed by global k after capture. */
typedef struct {
  const CRPA_State *state;
  const dcomplex *local_base; /* Local owner memory, readable after publish. */
  int nk,nowner,rank;
  int *target; /* Leader ranks on the parent communicator. */
  MPI_Win win;
} CRPA_CoeffPanels;
enum { CRPA_SYMMETRY_NONE=0, CRPA_SYMMETRY_AUTO=1, CRPA_SYMMETRY_TR=2, CRPA_SYMMETRY_COVARIANT=3 };
struct CRPA_Spatial;
/* Sparse projection in the same pair-column order as the dense tensor. */
typedef struct {
  int count,ncol;
  const int *pairs;
  const int (*entry)[2];
  int rotation_stride; /* Columns per spatial arm; zero for unrotated selection. */
  const dcomplex *const *rotations; /* Per-arm CWF sewing matrices; NULL entry is identity. */
} CRPA_OutputSelection;
typedef struct {
  int nrank,nk,np,na,nw,block,root;
  int solver_block; /* >0: distributed finite-q path; supplied-v API: distributed solve */
  int frequency_tile; /* <=0 means one frequency at a time */
  int constrained; /* 0 full P, 1 residual Pr, 2 target Pd (optional) */
  double kbt;
  dcomplex z;
  dcomplex *response; /* optional root-only compressed P, na x na per frequency */
  double chol_trace_tol; /* Ha; >0 explicitly selects on-demand pivoted Cholesky
                            with residual trace bound (PSD assumption); 0 keeps eigenvalue mode.
                            Requires solver_block>0 and 0<tol<=positive cutoff.
                            Not used with supplied-v or supplied-L APIs. */
  int symmetry; /* Optional response mesh reduction; zero preserves the full mesh. */
  const struct CRPA_Spatial *generated[2]; /* Borrowed primary/auxiliary covariant plans. */
  const CRPA_OutputSelection *output; /* Borrowed; NULL retains the dense output. */
  const CRPA_CoeffPanels *coeff_panels; /* Borrowed, auxiliary response only. */
} CRPA_Options;

/* Preserve the successful C1 integer closed-shell path when applicable. */
int CRPA_IsolatedClosedShell(const CRPA_State *state,double electrons);
size_t CRPA_OutputCount(const CRPA_Options *opt);
int CRPA_AccumulateOutputR(const CRPA_Options *opt,double qweight,const double q[3],
                      const int R[3],const dcomplex *qmatrix,dcomplex *result);

/* A real contracted PAO evaluator; xyz relative to the AO center.
   Must be safe for concurrent calls. Return NAN on invalid input. */
typedef double (*CRPA_Orbital)(void *ctx,int ao,const double xyz[3]);
typedef struct CRPA_ReciprocalTable CRPA_ReciprocalTable;
typedef struct {
  int nrad,npolar,nazimuth;
  double eta,rcut,gcut; /* bohr^-1, bohr, bohr^-1 */
  /* Zero preserves the legacy Ewald backend. Runtime table is borrowed. */
  int reciprocal,reciprocal_cholesky,lmax,ft_nr,ft_nu,ft_nphi;
  double cutoff_ry,dk;
  const CRPA_ReciprocalTable *table;
  double dielectric_cutoff_ry; /* 0: full Coulomb basis; positive: explicit cutoff. */
  int overlap_check,timing_detailed; /* Optional diagnostics, zero by default. */
} CRPA_EwaldOptions;

/* CWF coefficients A=C U, where U is the actual OpenMX mixing matrix.
   All arrays column-major. Target weights are diag(C^H S A A^H S C);
   these alone do not establish an isolated invariant subspace. */
int CRPA_MixCWF(int nao,int nb,int nw,const dcomplex *C,const dcomplex *U,dcomplex *A);
int CRPA_TargetWeights(int nao,int nb,int nw,const dcomplex *S,
                      const dcomplex *C,const dcomplex *A,double tolerance,double *d);

/* Construct all directed, overlapping pairs; caller frees *pairs. */
int CRPA_BuildPairs(int nao,const CRPA_AO *ao,const double a[3][3],
                    const double b[3][3],int *np,CRPA_Pair **pairs);
int CRPA_Vertex(int np,const CRPA_Pair *pair,const CRPA_State *left,
                const CRPA_State *right,int first,int nt,dcomplex *M);
int CRPA_FormFactor(int np,const CRPA_Pair *pair,const CRPA_State *left,
                    const CRPA_State *right,dcomplex *F);
/* Unrotated selection for supplied-L molecular response. Columns follow pairs[]. */
int CRPA_FormFactorSelected(int np,const CRPA_Pair *pair,const CRPA_State *left,
                    const CRPA_State *right,const CRPA_OutputSelection *selection,dcomplex *F);
/* Return the selected entries of F^H X, in selection->entry order. */
int CRPA_SelectedGram(int na,const CRPA_OutputSelection *selection,
                    const dcomplex *F,const dcomplex *X,dcomplex *out);

/* v=L^H L. L returned in column-major rank x np. Absolute threshold is
   in Ha, negative eigenvalues beyond roundoff are rejected. */
int CRPA_Factor(int np,const dcomplex *v,double cutoff,int *na,dcomplex **L);

/* All ranks call collectively, sharing state descriptors and map. The
   initial finite-q implementation replicates the states and L within the
   communicator. Dense output (nw*nw)^2 on root only, ordered F_ca^H W F_bd
   by matrix row=ca, column=bd; column pair index=a+nw*c for F_ac.
   Caller handles q weight, cell translation phase and Gamma-cell integral. */
int CRPA_Response(MPI_Comm comm,const CRPA_Options *opt,
                  const CRPA_State *state,const int *kq,
                  const CRPA_Pair *pair,const dcomplex *L,
                  dcomplex *bare,dcomplex *screened);

/* Collective distributed dielectric solve, using local partial P/FH.
   Requires CRPA_SCALAPACK and solver_block>0. P is not overwritten;
   FH is globally summed on return. Root receives small output matrices. */
int CRPA_SolveDistributed(MPI_Comm comm,const CRPA_Options *opt,
                  int nfreq,const dcomplex *frequency,const dcomplex *P,
                  dcomplex *FH,dcomplex *bare,dcomplex *screened);

/* Same contract, nfreq consecutive output blocks. Vertex construction
   and L*M are reused for all frequencies in the supplied tile. */
int CRPA_ResponseBatch(MPI_Comm comm,const CRPA_Options *opt,
                  const CRPA_State *state,const int *kq,
                  const CRPA_Pair *pair,const dcomplex *L,
                  int nfreq,const dcomplex *frequency,
                  dcomplex *bare,dcomplex *screened);

/* Finite-q full Coulomb matrix, reference local quadrature backend.
   No KS or transition-density plane-wave projection. The Ewald auxiliary
   reciprocal sum evaluates only local product charges. q=0 is unsupported.
   Output np x np, Ha. Caller chooses all convergence parameters. */
int CRPA_Coulomb(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                 const double a[3][3],const double b[3][3],
                 const double q[3],CRPA_Orbital orbital,void *ctx,
                 const CRPA_EwaldOptions *opt,dcomplex *v);

/* Collective hybrid Coulomb evaluation, result on root only. */
int CRPA_CoulombMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *opt,dcomplex *v);

/* Explicit Ewald head/body decomposition. K is Cartesian (bohr^-1);
   F_I(K)=integral b_I(r) exp(-iK.r) dr, Q_I=F_I(0).
   pair may be a caller-owned contiguous local slice of the pair table.
   No projection of KS states or transition density on plane waves. */
int CRPA_ProductFormFactors(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                  const double K[3],CRPA_Orbital orbital,void *ctx,
                  const CRPA_EwaldOptions *o,double *Q,dcomplex *F);
/* Nonzero reduced q only. v_head,ij = weight*conj(F_i)*F_j. */
int CRPA_HeadWeight(const double a[3][3],const double b[3][3],
                    const double q[3],const CRPA_EwaldOptions *o,
                    double K[3],double *weight);
/* Ewald short-range plus G!=0 long-range terms, including at Gamma.
   At Gamma the body is not yet the zero-mean periodic Green function. */
int CRPA_CoulombBodyMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,dcomplex *v);
/* Explicit zero-mean Gamma kernel, with finite Ewald truncation errors.
   Root only. Not a prescription for the Gamma-cell contribution to U. */
int CRPA_GammaNeutralMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *o,dcomplex *v);

/* Rank-local short-range cache. Use only with unchanged pair ordering,
   geometry, orbitals, quadrature and Ewald parameters on the same group.
   NULL means direct integration; insufficient budget never drops terms. */
typedef struct CRPA_CoulombCache CRPA_CoulombCache;
CRPA_CoulombCache *CRPA_CacheCreate(int rank,int nr,int np,size_t bytes);
void CRPA_CacheFree(CRPA_CoulombCache *cache);
int CRPA_CoulombCachedMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *opt,dcomplex *v,CRPA_CoulombCache *cache);

/* Complete finite-q calculation with a supplied physical Coulomb matrix. */
int CRPA_RunQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_Pair *pair,const dcomplex *v,
              double cutoff,dcomplex *bare,dcomplex *screened);

/* Native finite-q entry. Coulomb and its factor are shared over the
   frequency array. q=0 is rejected until an origin policy is supplied.
   Caller provides the q-compatible full state mesh and kq map.
   Each output is nfreq consecutive nw^4 blocks on root. */
int CRPA_Main(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_AO *ao,int nao,
              const double a[3][3],const double b[3][3],
              const double q[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,double cutoff,
              int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened);

/* Finite-q mesh driver; q and map arrays are [nq][3] and [nq][nk].
   Every q must be non-Gamma, with an explicit weight. No implicit
   normalization or claim of complete BZ integration. Results are on
   opt.root only, in [nR][nfreq][nw^4] order; overwritten on entry.
   ngroups is a caller-selected positive count; cache_bytes is per rank.
   State descriptors/coefficients remain replicated. solver_block>0 selects
   2D distributed Coulomb, factor, response and solve (CRPA_SCALAPACK).
   With chol_trace_tol>0, use on-demand factorization and omit the dense
   short-range q cache. The tolerance is not an eigenvalue cutoff. */
int CRPA_MeshFiniteQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nq,const double (*q)[3],const int *map,const double *qweight,
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened);

/* Integer q shifts on a uniform tensor k mesh (last axis fastest).
   Maps are generated on demand per q group, not stored as nq x nk. */
int CRPA_MeshGridQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int dims[3],const CRPA_AO *ao,int nao,
              const double a[3][3],const double b[3][3],
              int nq,const int (*steps)[3],const double *qweight,
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened);

/* Approved Gamma-cell midpoint rule A for a Gamma-centered uniform q mesh.
   Each split is positive and even. qdims must divide kdims axis-wise.
   auxdims = lcm(kdims, 2*qdims*split); all counts fit in int.
   No default division count is selected. */
typedef struct {
  int kdims[3],qdims[3],split[3],auxdims[3];
  int nk,naux,nq,nn;
} CRPA_GammaPlan;
int CRPA_GammaPlanA(const int kdims[3],const int qdims[3],
                   const int split[3],CRPA_GammaPlan *plan);
/* Full BZ quadrature: non-Gamma main q points and Gamma midpoint nodes.
   main/aux must be actual uniform ordered KS/CWF meshes, nested in origin
   and in the same physical model, Fermi function and CWF gauge.
   opt.nk is the main count. aux_nk is the actual supplied array length.
   Each stage uses at most ngroups groups; root outputs [nR][nfreq][nw^4].
   Weights are normalized to the full BZ; numerical convergence is not implied. */
int CRPA_BZGammaA(MPI_Comm comm,CRPA_Options opt,const CRPA_GammaPlan *plan,
              const CRPA_State *main,const CRPA_State *aux,int aux_nk,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened);

/* A caller-supplied finite-q quadrature node for the Gamma cell.
   weight is normalized to the entire BZ, not to the Gamma cell.
   Each node has its own complete uniform electronic mesh and exact k+q
   map; no interpolation, Gamma policy, or quadrature rule is selected.
   All ranks see identical node metadata and state descriptors. */
typedef struct {
  double q[3],weight;
  int nk;
  const CRPA_State *state;
  const int *kq;
} CRPA_GammaNode;
/* Evaluate and integrate explicitly supplied nonzero nodes.
   Outputs overwrite [nR][nfreq][nw^4] on opt.root; no full BZ claim.
   The cell_weight is the Gamma-cell fraction of the BZ. */
int CRPA_GammaCell(MPI_Comm comm,CRPA_Options opt,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nn,const CRPA_GammaNode *node,double cell_weight,
              int nR,const int (*R)[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,double cutoff,int nfreq,
              const dcomplex *frequency,dcomplex *bare,dcomplex *screened);

/* Accumulate a single q contribution into a requested lattice cell.
   Explicitly does not infer completeness of a BZ quadrature. */
int CRPA_AccumulateR(int nw,double qweight,const double q[3],
                     const int R[3],const dcomplex *qmatrix,dcomplex *result);
#ifdef CRPA_OPENMX
/* Geometry/primitive PAO bridge. The CWF caller supplies its state views,
   MP and the communicator; contracted PAOs are not yet supported. */
int CRPA_OpenMX(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
                const int *kq,const int *MP,const double q[3],
                const CRPA_EwaldOptions *ewald,double cutoff,
                int nfreq,const dcomplex *frequency,
                dcomplex *bare,dcomplex *screened);
#endif
#endif
