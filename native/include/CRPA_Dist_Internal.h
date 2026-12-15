#ifndef CRPA_DIST_INTERNAL_H
#define CRPA_DIST_INTERNAL_H
#include "CRPA_Native.h"
#include <math.h>

/* Zero source process, row-major BLACS grid. */
static inline void CRPA_GridShape(int nr,int *pr,int *pc)
{
  *pc=(int)sqrt((double)nr);
  while(nr%*pc)(*pc)--;
  *pr=nr/ *pc;
}
static inline int CRPA_LocalSize(int n,int b,int p,int np)
{
  int f=n/b,r=n%b;
  return (f/np)*b+(p<f%np?b:(p==f%np?r:0));
}
static inline int CRPA_GlobalIndex(int i,int b,int p,int np)
{
  return (int)(((long long)(i/b)*np+p)*b+i%b);
}
CRPA_CoulombCache *CRPA_CacheCreateDist(int rank,int nr,int np,int block,size_t bytes);
int CRPA_CoulombTile(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                   const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *opt,int mr,int mc,int ld,
                   const int *rows,const int *cols,dcomplex *v,CRPA_CoulombCache *cache);
/* One-dimensional cyclic local rows for on-demand factorization. */
typedef struct CRPA_ColumnContext CRPA_ColumnContext;
int CRPA_ColumnOpen(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                   const double a[3][3],const double b[3][3],const double q[3],
                   CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *opt,
                   int rank,int nr,CRPA_ColumnContext **out);
void CRPA_ColumnClose(CRPA_ColumnContext *c);
CRPA_CoulombCache *CRPA_CacheCreateColumn(int rank,int nr,int np,size_t bytes);
int CRPA_ColumnOpenCached(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                    const double a[3][3],const double b[3][3],const double q[3],
                    CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *opt,
                    int rank,int nr,CRPA_ColumnContext **out,CRPA_CoulombCache *cache);
/* pivot=-1: local diagonal. Otherwise return local V_{i,pivot}. */
int CRPA_ColumnEvaluate(CRPA_ColumnContext *c,int pivot,dcomplex *out);
int CRPA_TransitionWeight(const CRPA_Options *o,const CRPA_State *l,const CRPA_State *r,
                  int n,int m,dcomplex *w);
int CRPA_ValidateResponse(const CRPA_Options *o,const CRPA_State *s,const int *kq,
                    const CRPA_Pair *p);
int CRPA_ValidateResponseStorage(const CRPA_Options *o,const CRPA_State *s,const int *kq,
                              const CRPA_Pair *p,int distributed_c);
/* Certified spatial or magnetic operations on a particular electronic mesh.
   Q acts on fractional reciprocal coordinates; t is Cartesian bohr.
   U is the constant CWF sewing matrix after a common lattice shift. */
typedef struct {
  int Q[3][3];
  double O[3][3],t[3];
  dcomplex *U;
  int *kmap;
  int antiunitary; /* Q/O include the antiunitary sign. */
} CRPA_SpatialOp;
typedef struct CRPA_Spatial {
  int n,nw,nk;
  CRPA_SpatialOp *op;
} CRPA_Spatial;
void CRPA_SpinRotation(const double O[3][3],int collinear,int anti,dcomplex u[4]);
/* rhs contains transformed C and A in columns [0,n) and [n+nw,n+2*nw). */
int CRPA_SpinorSewing(const CRPA_State *a,const CRPA_State *b,int anti,int constrained,double kbt,
                     dcomplex *lu,dcomplex *rhs,dcomplex *U,int *ip);
void CRPA_SpatialTensor(int nw,const dcomplex *U,const dcomplex *src,dcomplex *dst,
                       dcomplex *tmp,dcomplex *D,int transpose);
/* Mesh-owned, q-independent AO contraction indices and optional phases. */
typedef struct {
  int nr,ng;
  int *rid,*first;
  size_t *ao; /* one dense AO index per contiguous pair group */
  int (*R)[3];
  dcomplex *ph;
  const int *tr_k; /* Borrowed mesh inversion map; NULL disables exchange folding. */
  const CRPA_Spatial *spatial;
  int dims[3]; /* Zero for a non-tensor mesh. */
} CRPA_AOPrepared;
int CRPA_DistributedQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_Pair *pair,const CRPA_AO *ao,
              const double a[3][3],const double b[3][3],const double q[3],
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened,CRPA_CoulombCache *cache,
              const CRPA_AOPrepared *prep);
/* Real harmonic index is L*L+L+M; M>0 cosine, M<0 sine, no CS phase.
   The type callback returns species, native orbital, L, radial index, M;
   M=INT_MAX selects the generic angular projection for that orbital. */
typedef int (*CRPA_AOType)(void *,int,int *,int *,int *,int *,int *);
typedef double (*CRPA_Radial)(void *,int,double);
typedef struct { double K[3],scale; int G[3]; } CRPA_ReciprocalG;
/* Same Cartesian Ry criterion as CRPA_ReciprocalList. */
static inline int CRPA_ReciprocalInside(const CRPA_ReciprocalG *g,double cutoff_ry)
{
  return g->K[0]*g->K[0]+g->K[1]*g->K[1]+g->K[2]*g->K[2]<=cutoff_ry;
}
static inline int CRPA_DielectricReduced(const CRPA_EwaldOptions *e)
{
  return e->dielectric_cutoff_ry>0&&e->dielectric_cutoff_ry<e->cutoff_ry;
}
int CRPA_ReciprocalPrepare(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
    const CRPA_AO *ao,CRPA_Orbital orbital,void *ctx,CRPA_AOType type,
    CRPA_Radial radial,const CRPA_EwaldOptions *o,int exchange,int covariant,CRPA_ReciprocalTable **out);
int CRPA_ReciprocalExchange(const CRPA_ReciprocalTable *t);
int CRPA_ReciprocalCovariant(const CRPA_ReciprocalTable *t);
const double *CRPA_ReciprocalCenter(const CRPA_ReciprocalTable *t,int ip);
int CRPA_AngularClosed(const CRPA_EwaldOptions *e,const double O[3][3]);
int CRPA_HarmonicRotation(const double O[3][3],double H[4][7][7]);
int CRPA_GMap(const CRPA_SpatialOp *op,const double q[3],const double target[3],
    int ng,const CRPA_ReciprocalG *G,int nt,const CRPA_ReciprocalG *H,int *map);
void CRPA_ReciprocalFree(CRPA_ReciprocalTable *t);
/* Primary scalar KS mesh: unweighted K=0 overlap, independent of Coulomb. */
int CRPA_ReciprocalOverlapCheck(MPI_Comm comm,int root,const CRPA_ReciprocalTable *t,
    const CRPA_Pair *pair,int nk,const CRPA_State *state);
int CRPA_ReciprocalList(const double a[3][3],const double b[3][3],
    const double q[3],double cutoff_ry,int *ng,CRPA_ReciprocalG **G);
/* The table and caller-owned rows must remain unchanged until plan release. */
typedef struct CRPA_ReciprocalRows CRPA_ReciprocalRows;
CRPA_ReciprocalRows *CRPA_ReciprocalRowsMake(const CRPA_ReciprocalTable *t,int np,int nr,const int *rows);
void CRPA_ReciprocalRowsFree(CRPA_ReciprocalRows *plan);
/* Local prepared-row metadata; zero means the optional cache is inactive. */
void CRPA_ReciprocalRowsStats(const CRPA_ReciprocalRows *plan,int *nr,int *ngroup,int *ncenter);
/* Optional caller-owned local F2 counters (zero-initialize before use). */
typedef struct {
  long long calls,columns,f2_calls,fallback_calls,f2_columns,f2_blocks,shared_columns;
  int max_width;
  size_t scratch_peak_bytes;
} CRPA_F2Stats;
int CRPA_ReciprocalFillPreparedStats(const CRPA_ReciprocalRows *plan,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X,CRPA_F2Stats *stats);
int CRPA_ReciprocalFillPrepared(const CRPA_ReciprocalRows *plan,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X);
int CRPA_ReciprocalFill(const CRPA_ReciprocalTable *t,int np,int nr,const int *rows,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X);
int CRPA_BuildIsolatedPairs(int nao,const CRPA_AO *ao,int *np,CRPA_Pair **pairs);
int CRPA_IsolatedCoulomb(MPI_Comm comm,int root,int np,const CRPA_ReciprocalTable *table,
    const CRPA_EwaldOptions *o,dcomplex *v);
int CRPA_ResponseIsolatedBatch(MPI_Comm comm,const CRPA_Options *o,
    const CRPA_State *state,const CRPA_Pair *pair,const dcomplex *L,
    int nfreq,const dcomplex *frequency,dcomplex *bare,dcomplex *screened);
#endif
