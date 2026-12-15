#include "CRPA_Dist_Internal.h"
#include "CRPA_CWF_Capture.h"
#include <math.h>
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <float.h>
#ifdef CRPA_OPENMX
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#endif

static int agreed(MPI_Comm comm,int bad)
{
  int all;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

typedef struct { int R[3],ip; } CRPA_RIndex;

static int compare_R(const void *a,const void *b)
{
  const CRPA_RIndex *x=a,*y=b;
  for(int i=0;i<3;i++)if(x->R[i]!=y->R[i])return x->R[i]<y->R[i]?-1:1;
  return 0;
}

static void free_ao(CRPA_AOPrepared *p)
{
  free(p->rid);free(p->first);free(p->ao);free(p->R);free(p->ph);
  memset(p,0,sizeof(*p));
}

/* Retain only q-independent data; the Coulomb factor is never cached here. */
static int prepare_ao(int np,int nao,int nk,const CRPA_Pair *pair,
                   const CRPA_State *state,int reuse,CRPA_AOPrepared *p)
{
  CRPA_RIndex *idx=NULL;
  if(np<=0||nao<=0||nk<=0||(size_t)nao>SIZE_MAX/(size_t)nao||
     (size_t)np>SIZE_MAX/sizeof(*idx)||(size_t)np>SIZE_MAX/sizeof(*p->ao)||
     (size_t)np>SIZE_MAX/sizeof(*p->R)||
     (size_t)np+1>SIZE_MAX/sizeof(*p->first))return 1;
  idx=malloc((size_t)np*sizeof(*idx));
  p->rid=malloc((size_t)np*sizeof(*p->rid));
  p->ao=malloc((size_t)np*sizeof(*p->ao));
  p->first=malloc(((size_t)np+1)*sizeof(*p->first));
  p->R=malloc((size_t)np*sizeof(*p->R));
  if(!idx||!p->rid||!p->ao||!p->R||!p->first){free(idx);free_ao(p);return 1;}
  for(int i=0;i<np;i++){
    memcpy(idx[i].R,pair[i].R,sizeof(idx[i].R));idx[i].ip=i;
    size_t ix=pair[i].mu+(size_t)pair[i].nu*nao;
    if(!p->ng||p->ao[p->ng-1]!=ix){
      p->ao[p->ng]=ix;p->first[p->ng++]=i;
    }
  }
  p->first[p->ng]=np;
  qsort(idx,(size_t)np,sizeof(*idx),compare_R);
  for(int i=0;i<np;i++){
    if(!i||compare_R(idx+i-1,idx+i)){
      memcpy(p->R[p->nr++],idx[i].R,sizeof(idx[i].R));
    }
    p->rid[idx[i].ip]=p->nr-1;
  }
  free(idx);
  /* Failure to allocate the optional table is an exact on-demand fallback. */
  if(reuse&&(size_t)nk<=((size_t)32*1024*1024)/sizeof(*p->ph)/(size_t)p->nr){
    p->ph=malloc((size_t)nk*p->nr*sizeof(*p->ph));
    if(p->ph){
      const double pi2=2*acos(-1.0);
      #pragma omp parallel for schedule(static)
      for(int k=0;k<nk;k++)for(int j=0;j<p->nr;j++){
        const int *R=p->R[j];const double *x=state[k].k;
        double t=pi2*remainder(x[0]*R[0]+x[1]*R[1]+x[2]*R[2],1.0);
        p->ph[j+(size_t)k*p->nr]=(dcomplex){cos(t),sin(t)};
      }
    }
  }
  return 0;
}

static int run_prepared_q(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_AO *ao,int nao,
              const double a[3][3],const double b[3][3],
              const double q[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,double cutoff,
              int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened,int np,const CRPA_Pair *pair,
              CRPA_CoulombCache *cache,const CRPA_AOPrepared *prep)
{
  int rank,nr,bad=0;
  size_t nout;
  dcomplex *v=NULL,*L=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=opt.root<0||opt.root>=nr||opt.nk<=0||opt.nw<=0||opt.nw>46340||
      nao<=0||nfreq<=0||!frequency||!state||!kq||!ao||!a||!b||!q||!ewald||
      !orbital||np<=0||!pair||!isfinite(cutoff)||cutoff<0||
      !isfinite(opt.chol_trace_tol)||opt.chol_trace_tol<0||
      (opt.chol_trace_tol>0&&(opt.solver_block<=0||cutoff<=0||opt.chol_trace_tol>cutoff))||
      sizeof(dcomplex)!=2*sizeof(double);
  if(rank==opt.root&&(!bare||!screened))bad=1;
  if(agreed(comm,bad))return 1;
  nout=CRPA_OutputCount(&opt);
  if(!nout||nout>SIZE_MAX/(size_t)nfreq/sizeof(dcomplex))return 1;
  if(opt.output&&((!state[0].nspinor&&opt.symmetry!=CRPA_SYMMETRY_NONE&&opt.symmetry!=CRPA_SYMMETRY_COVARIANT)||!ewald->reciprocal||
                  ewald->reciprocal_cholesky||opt.solver_block<=0))return 1;
  for(int l=0;l<3;l++)if(!isfinite(q[l]))bad=1;
  if(!bad&&remainder(q[0],1.0)==0&&remainder(q[1],1.0)==0&&remainder(q[2],1.0)==0)bad=1;
  for(int k=0;k<opt.nk;k++){
    if(kq[k]<0||kq[k]>=opt.nk||state[k].nao!=nao){bad=1;continue;}
    for(int l=0;l<3;l++){
      double d=state[k].k[l]+q[l]-state[kq[k]].k[l];
      if(!isfinite(d)||fabs(remainder(d,1.0))>1e-10)bad=1;
    }
  }
  if(agreed(comm,bad))return 1;
  opt.np=np;opt.response=NULL;
  if(ewald->reciprocal&&(!ewald->table||opt.solver_block<=0))return 1;
  if(opt.solver_block>0)
    return CRPA_DistributedQ(comm,opt,state,kq,pair,ao,a,b,q,orbital,ctx,ewald,
                 cutoff,nfreq,frequency,bare,screened,cache,prep);
  if(rank==opt.root){
    if((size_t)np>SIZE_MAX/(size_t)np/sizeof(*v))bad=1;
    else v=malloc((size_t)np*np*sizeof(*v));
    if(!v)bad=1;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  bad=CRPA_CoulombCachedMPI(comm,opt.root,np,pair,ao,a,b,q,orbital,ctx,ewald,v,cache);
  if(!bad&&rank==opt.root)bad=CRPA_Factor(np,v,cutoff,&opt.na,&L);
  free(v);v=NULL;
  if(agreed(comm,bad)){bad=1;goto done;}
  if(MPI_Bcast(&opt.na,1,MPI_INT,opt.root,comm)!=MPI_SUCCESS){bad=1;goto done;}
  if(opt.na<=0||(long long)opt.na*np>INT_MAX/2){bad=1;goto done;}
  if(rank!=opt.root)L=malloc((size_t)opt.na*np*sizeof(*L));
  if(agreed(comm,L==NULL)){bad=1;goto done;}
  if(MPI_Bcast(L,2*opt.na*np,MPI_DOUBLE,opt.root,comm)!=MPI_SUCCESS){bad=1;goto done;}
  /* Share Coulomb across all frequencies and vertices within each tile. */
  for(int iw=0;iw<nfreq;){
    int count=nfreq-iw,tile=opt.frequency_tile>0?opt.frequency_tile:1;
    if(count>tile)count=tile;
    if(CRPA_ResponseBatch(comm,&opt,state,kq,pair,L,count,frequency+iw,
           rank==opt.root?bare+(size_t)iw*nout:NULL,
           rank==opt.root?screened+(size_t)iw*nout:NULL)){
      bad=1;break;
    }
    iw+=count;
  }
done:
  free(L);free(v);return bad;
}

size_t CRPA_OutputCount(const CRPA_Options *opt)
{
  if(!opt||opt->nw<=0||opt->nw>46340)return 0;
  if(opt->output)return opt->output->count>0?(size_t)opt->output->count:0;
  size_t n=(size_t)opt->nw*opt->nw;
  return n>SIZE_MAX/n/sizeof(dcomplex)?0:n*n;
}

static int accumulate_r(size_t n,double qweight,const double q[3],
                      const int R[3],const dcomplex *qmatrix,dcomplex *result)
{
  double phase,c,s;
  if(!n||!q||!R||!qmatrix||!result||!isfinite(qweight)||qweight<0)return 1;
  phase=-2*acos(-1.0)*remainder(q[0]*R[0]+q[1]*R[1]+q[2]*R[2],1.0);
  if(!isfinite(phase))return 1;
  c=qweight*cos(phase);s=qweight*sin(phase);
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<n;i++){
    dcomplex z=qmatrix[i];
    result[i].r+=c*z.r-s*z.i;result[i].i+=c*z.i+s*z.r;
  }
  return 0;
}


int CRPA_AccumulateOutputR(const CRPA_Options *opt,double qweight,const double q[3],
                      const int R[3],const dcomplex *qmatrix,dcomplex *result)
{
  return accumulate_r(CRPA_OutputCount(opt),qweight,q,R,qmatrix,result);
}

int CRPA_AccumulateR(int nw,double qweight,const double q[3],
                     const int R[3],const dcomplex *qmatrix,dcomplex *result)
{
  CRPA_Options opt={0};opt.nw=nw;
  return CRPA_AccumulateOutputR(&opt,qweight,q,R,qmatrix,result);
}

int CRPA_Main(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_AO *ao,int nao,
              const double a[3][3],const double b[3][3],
              const double q[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,double cutoff,
              int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened)
{
  CRPA_Pair *pair=NULL;int np=0,bad;
  CRPA_AOPrepared prep={0};
  bad=CRPA_BuildPairs(nao,ao,a,b,&np,&pair);
  if(agreed(comm,bad)){free(pair);return 1;}
  if(opt.solver_block>0)bad=prepare_ao(np,nao,opt.nk,pair,state,0,&prep);
  if(agreed(comm,bad)){free_ao(&prep);free(pair);return 1;}
  bad=run_prepared_q(comm,opt,state,kq,ao,nao,a,b,q,orbital,ctx,ewald,
                    cutoff,nfreq,frequency,bare,screened,np,pair,NULL,&prep);
  free_ao(&prep);free(pair);return bad;
}

static int reduce_result(MPI_Comm leaders,int root,dcomplex *local,
                         dcomplex *out,size_t n)
{
  int bad=0;
  for(size_t off=0;off<n;){
    size_t count=n-off;
    if(count>INT_MAX/2)count=INT_MAX/2;
    if(MPI_Reduce(root?MPI_IN_PLACE:local+off,root?out+off:NULL,
                  (int)(2*count),MPI_DOUBLE,MPI_SUM,0,leaders)!=MPI_SUCCESS)bad=1;
    off+=count;
  }
  return bad;
}

/* Integer periodic mesh index. No interpolation of electronic states. */
static int symmetry_index(const int dims[3],const int x[3])
{
  int id=0;
  for(int l=0;l<3;l++){int j=x[l]%dims[l];if(j<0)j+=dims[l];id=id*dims[l]+j;}
  return id;
}
static int symmetry_reverse(int k,const int dims[3],const int offset[3])
{
  int j[3]={k/dims[2]/dims[1],k/dims[2]%dims[1],k%dims[2]},x[3];
  for(int l=0;l<3;l++)x[l]=(int)(((long long)offset[l]-j[l])%dims[l]);
  return symmetry_index(dims,x);
}
static int symmetry_conjugate(const dcomplex *a,const dcomplex *b,size_t n)
{
  if(!a||!b)return 0;
  for(size_t i=0;i<n;i++)if(a[i].r!=b[i].r||a[i].i!=-b[i].i)return 0;
  return 1;
}
/* A self-inverse KS column may have a scalar phase. Reject arbitrary
   mixing of degenerate states rather than changing diagonal target weights. */
static int symmetry_real_columns(const dcomplex *c,int nao,int nb)
{
  if(!c)return 0;
  for(int n=0;n<nb;n++){
    const dcomplex *v=c+(size_t)n*nao;int j=0;
    while(j<nao&&v[j].r==0&&v[j].i==0)j++;
    if(j==nao)return 0;
    for(int i=0;i<nao;i++)if(v[i].i*v[j].r-v[i].r*v[j].i!=0)return 0;
  }
  return 1;
}
static int symmetry_capture(MPI_Comm comm,const CRPA_State *s,int nk,
                            const int dims[3],int *tr)
{
  int rank,nr,bad=0,offset[3]={0};
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  for(int l=0;l<3;l++){
    double x=remainder(-2*s[0].k[l],1.0)*dims[l],j=round(x);
    if(!isfinite(x)||fabs(x-j)>1e-8)bad=1;
    else offset[l]=(int)j;
  }
  if(agreed(comm,bad))return 1;
  for(int k=0;k<nk;k++)tr[k]=symmetry_reverse(k,dims,offset);
  for(long long ik=rank;ik<nk;ik+=nr){
    int k=(int)ik,j=symmetry_reverse(k,dims,offset);
    if(k>j)continue;
    const CRPA_State *a=s+k,*b=s+j;
    int invalid=symmetry_reverse(j,dims,offset)!=k||
       a->nao!=b->nao||a->nb!=b->nb||a->nw!=b->nw||
       a->weight!=b->weight||!a->E||!b->E||!a->f||!b->f||
       !a->df||!b->df||!a->d||!b->d;
    for(int l=0;l<3;l++)if(!isfinite(a->k[l]+b->k[l])||
        fabs(remainder(a->k[l]+b->k[l],1.0))>1e-10)invalid=1;
    if(!invalid){
      for(int n=0;n<a->nb;n++)if(a->E[n]!=b->E[n]||a->f[n]!=b->f[n]||
          a->df[n]!=b->df[n]||a->d[n]!=b->d[n])invalid=1;
      if(k==j){if(!symmetry_real_columns(a->C,a->nao,a->nb))invalid=1;}
      else if(!symmetry_conjugate(a->C,b->C,(size_t)a->nao*a->nb))invalid=1;
      if(!symmetry_conjugate(a->A,b->A,(size_t)a->nao*a->nw))invalid=1;
    }
    if(invalid)tr[k]=tr[j]=-1;
  }
  /* Each inversion orbit has one owner. Keep only certified partners. */
  return MPI_Allreduce(MPI_IN_PLACE,tr,nk,MPI_INT,MPI_MIN,comm)!=MPI_SUCCESS;
}

/* Spatial symmetry of the existing finite angular quadrature. */
#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zgesv,ZGESV)(int*,int*,dcomplex*,int*,int*,dcomplex*,int*,int*);

typedef struct {
  int dst[7],L[3];
  double coef[7];
} CRPA_AORotation;

static dcomplex smul(dcomplex a,dcomplex b)
{return (dcomplex){a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static dcomplex sconj(dcomplex a){a.i=-a.i;return a;}
static void sadd(dcomplex *a,dcomplex b){a->r+=b.r;a->i+=b.i;}
static dcomplex sphase(double x)
{
  double t=2*acos(-1.0)*remainder(x,1.0);
  return (dcomplex){cos(t),sin(t)};
}
static double sdot(const double a[3],const double b[3])
{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static void srotate(const double O[3][3],const double x[3],double y[3])
{for(int l=0;l<3;l++)y[l]=sdot(O[l],x);}
static int sinteger(double x,int *j)
{
  double y=round(x);
  if(!isfinite(x)||fabs(x-y)>1e-8||y<INT_MIN||y>INT_MAX)return 1;
  *j=(int)y;return 0;
}
/* Integer geometry matching is restricted to arithmetic roundoff.
   The existing mesh-index tolerance is used separately for mesh lookup. */
static int sgeom_integer(double x,int *j)
{
  double y=round(x);
  if(!isfinite(x)||fabs(x-y)>64*DBL_EPSILON*fmax(1,fabs(x))||y<INT_MIN||y>INT_MAX)return 1;
  *j=(int)y;return 0;
}
/* Quadrantal trigonometry is exact; other angles use the quadrature grid. */
static void sangle(long long j,int n,double *c,double *s)
{
  j%=n;if(j<0)j+=n;
  if((4*j)%n==0){
    static const double cc[4]={1,0,-1,0},ss[4]={0,1,0,-1};
    int h=(int)(4*j/n);*c=cc[h];*s=ss[h];
  }else{double x=2*acos(-1.0)*(double)j/n;*c=cos(x);*s=sin(x);}
}
typedef struct {int v[3];double x[3];} CRPA_LatticeVector;

/* Discover metric-preserving integer lattice maps in the supplied basis,
   including non-orthogonal and non-reduced cells. The resource bound is
   on enumeration work, never a physical symmetry threshold. */
static int lattice_vectors(const double a[3][3],const double b[3][3],int axis,
    CRPA_LatticeVector **out,int *n)
{
  double r2=sdot(a[axis],a[axis]),pi2=2*acos(-1.0);
  int bound[3];size_t count=1,cap=0;
  *out=NULL;*n=0;
  if(!isfinite(r2)||r2<=0)return 1;
  for(int l=0;l<3;l++){
    double v=ceil(sqrt(r2)*sqrt(sdot(b[l],b[l]))/pi2+1e-8);
    if(!isfinite(v)||v<0||v>INT_MAX/2-1)return 1;
    bound[l]=(int)v;
    size_t m=2*(size_t)bound[l]+1;
    if(m>1048576/count)return 1;
    count*=m;
  }
  for(int i=-bound[0];i<=bound[0];i++)for(int j=-bound[1];j<=bound[1];j++)
    for(int k=-bound[2];k<=bound[2];k++){
      CRPA_LatticeVector v={{i,j,k},{0}};
      for(int l=0;l<3;l++)v.x[l]=i*a[0][l]+j*a[1][l]+k*a[2][l];
      if(fabs(sdot(v.x,v.x)-r2)>64*DBL_EPSILON*r2)continue;
      if((size_t)*n==cap){
        size_t next=cap?2*cap:16;
        CRPA_LatticeVector *p=realloc(*out,next*sizeof(**out));
        if(!p){free(*out);*out=NULL;*n=0;return 1;}
        *out=p;cap=next;
      }
      (*out)[(*n)++]=v;
    }
  return !*n;
}
static int lattice_same_dot(const double a[3],const double b[3],const double x[3],const double y[3])
{
  double scale=sqrt(sdot(a,a)*sdot(b,b));
  return fabs(sdot(a,b)-sdot(x,y))<=64*DBL_EPSILON*scale;
}
static int spatial_lattice(const double a[3][3],const double b[3][3],
                           CRPA_SpatialOp op[48],int *n)
{
  CRPA_LatticeVector *v[3]={NULL,NULL,NULL};int nv[3]={0},bad=0;
  *n=0;
  for(int l=0;l<3;l++)if(lattice_vectors(a,b,l,v+l,nv+l)){bad=1;goto done;}
  if((size_t)nv[0]>1048576/(size_t)nv[1]||
     (size_t)nv[0]*nv[1]>1048576/(size_t)nv[2]){bad=1;goto done;}
  for(int i=0;i<nv[0];i++)for(int j=0;j<nv[1];j++){
    if(!lattice_same_dot(a[0],a[1],v[0][i].x,v[1][j].x))continue;
    for(int k=0;k<nv[2];k++){
      CRPA_LatticeVector *w[3]={v[0]+i,v[1]+j,v[2]+k};
      if(!lattice_same_dot(a[0],a[2],w[0]->x,w[2]->x)||
         !lattice_same_dot(a[1],a[2],w[1]->x,w[2]->x))continue;
      int identity=1;
      for(int l=0;l<3;l++)for(int m=0;m<3;m++)if(w[m]->v[l]!=(l==m))identity=0;
      if(identity)continue;
      CRPA_SpatialOp c={0};double pi2=2*acos(-1.0);
      for(int l=0;l<3;l++)for(int m=0;m<3;m++)
        for(int h=0;h<3;h++)c.O[l][m]+=w[h]->x[l]*b[h][m]/pi2;
      int valid=1;
      for(int l=0;l<3;l++)for(int m=0;m<3;m++)
        if(fabs(sdot(c.O[l],c.O[m])-(l==m))>64*DBL_EPSILON*3)valid=0;
      if(!valid)continue;
      /* Three-dimensional crystallographic point groups have <=48 rotations. */
      if(*n>=47){bad=1;goto done;}
      op[(*n)++]=c;
    }
  }
done:
  for(int l=0;l<3;l++)free(v[l]);
  return bad;
}
/* Use exact sparse angular coefficients for rotations/reflections in
   the native azimuth grid. Other 3D rotations use the polynomial rule. */
static int spatial_harmonics(CRPA_SpatialOp *op,int nphi,double H[4][7][7])
{
  double (*O)[3]=op->O,eps=64*DBL_EPSILON*3;
  if(fabs(O[0][2])+fabs(O[1][2])+fabs(O[2][0])+fabs(O[2][1])<=eps&&
     fabs(fabs(O[2][2])-1)<=eps){
    double x=atan2(O[1][0],O[0][0])*nphi/(2*acos(-1.0));
    long long angle=llround(x);
    int xy=O[0][0]*O[1][1]-O[0][1]*O[1][0]<0?-1:1,z=O[2][2]<0?-1:1;
    double c,s;sangle(angle,nphi,&c,&s);
    if(fabs(O[0][0]-c)+fabs(O[1][0]-s)+fabs(O[0][1]+xy*s)+fabs(O[1][1]-xy*c)<=eps){
      memset(O,0,sizeof(op->O));O[0][0]=c;O[0][1]=-xy*s;O[1][0]=s;O[1][1]=xy*c;O[2][2]=z;
      memset(H,0,4*7*7*sizeof(double));
      for(int l=0;l<4;l++){
        H[l][l][l]=(z<0&&l%2)?-1:1;
        for(int m=1;m<=l;m++){
          sangle((long long)m*angle,nphi,&c,&s);
          double p=z<0&&((l+m)%2)?-1:1;
          H[l][l+m][l+m]=p*c;H[l][l-m][l+m]=p*s;
          H[l][l+m][l-m]=-p*xy*s;H[l][l-m][l-m]=p*xy*c;
        }
      }
      return 0;
    }
  }
  return CRPA_HarmonicRotation(op->O,H);
}

static int spatial_paircmp(const void *a,const void *b)
{
  const CRPA_Pair *x=a,*y=b;
  if(x->mu!=y->mu)return x->mu<y->mu?-1:1;
  if(x->nu!=y->nu)return x->nu<y->nu?-1:1;
  for(int l=0;l<3;l++)if(x->R[l]!=y->R[l])return x->R[l]<y->R[l]?-1:1;
  return 0;
}
static int spatial_geometry(const CRPA_AO *ao,int nao,const double a[3][3],
    const double b[3][3],CRPA_SpatialOp *op,const double H[4][7][7],
    int target,CRPA_AORotation *rot,int shift[3],int D[3][3],int allow_unmarked)
{
  double pi2=2*acos(-1.0),x[3];
  for(int j=0;j<3;j++){
    srotate(op->O,a[j],x);
    for(int i=0;i<3;i++)if(sgeom_integer(sdot(b[i],x)/pi2,&D[i][j]))return 1;
    srotate(op->O,b[j],x);
    for(int i=0;i<3;i++)if(sgeom_integer(sdot(a[i],x)/pi2,&op->Q[i][j]))return 1;
  }
  /* D^T Q = I. This also proves the integer lattice bijection. */
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){
    long long v=0;for(int l=0;l<3;l++)v+=(long long)D[l][i]*op->Q[l][j];
    if(v!=(i==j))return 1;
  }
  srotate(op->O,ao[0].tau,x);
  for(int l=0;l<3;l++)op->t[l]=ao[target].tau[l]-x[l];
  int have_shift=0;
  for(int mu=0;mu<nao;mu++){
    const CRPA_AO *u=ao+mu;int base=-1,L[3],mag=u->mag;
    if(u->atom<=0||u->ell<0||u->ell>3||mag < -u->ell||mag>u->ell)return 1;
    srotate(op->O,u->tau,x);
    for(int l=0;l<3;l++)x[l]+=op->t[l];
    for(int nu=0;nu<nao;nu++)if(ao[nu].orb==0&&ao[nu].species==u->species&&ao[nu].rc==u->rc){
      double delta[3];int cell[3],bad=0;
      for(int l=0;l<3;l++)delta[l]=x[l]-ao[nu].tau[l];
      for(int l=0;l<3;l++)bad|=sgeom_integer(sdot(delta,b[l])/pi2,cell+l);
      if(!bad){
        if(base>=0)return 1;
        base=nu;memcpy(L,cell,sizeof(L));
      }
    }
    if(base<0||ao[base].guides!=u->guides)return 1;
    if(u->guides>0){
      if(!have_shift){memcpy(shift,L,sizeof(L));have_shift=1;}
      else if(memcmp(shift,L,sizeof(L)))return 1;
    }
    memcpy(rot[mu].L,L,sizeof(L));
    for(int h=0;h<7;h++){
      rot[mu].dst[h]=-1;rot[mu].coef[h]=0;
      if(h>=2*u->ell+1)continue;
      rot[mu].coef[h]=H[u->ell][h][mag+u->ell];
      if(rot[mu].coef[h]==0)continue;
      for(int nu=base;nu<nao&&ao[nu].atom==ao[base].atom;nu++)
        if(ao[nu].ell==u->ell&&ao[nu].radial==u->radial&&ao[nu].mag==h-u->ell){
          if(rot[mu].dst[h]>=0)return 1;
          rot[mu].dst[h]=nu;
        }
      if(rot[mu].dst[h]<0)return 1;
    }
  }
  return !have_shift&&!allow_unmarked;
}
/* Require the actual product expansion centers and all transformed pairs. */
static int spatial_pairs(MPI_Comm comm,const CRPA_SpatialOp *op,
    const CRPA_AORotation *rot,const int D[3][3],const double a[3][3],
    const double b[3][3],int np,const CRPA_Pair *pair,const CRPA_ReciprocalTable *table)
{
  int rank,nr,bad=0;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  for(long long ii=rank;ii<np&&!bad;ii+=nr){
    int ip=(int)ii;const CRPA_Pair *p=pair+ip;
    const CRPA_AORotation *u=rot+p->mu,*v=rot+p->nu;
    CRPA_Pair key={0};double center[3];
    const double *src=CRPA_ReciprocalCenter(table,ip);
    if(!src){bad=1;break;}
    srotate(op->O,src,center);
    for(int l=0;l<3;l++){
      center[l]+=op->t[l];
      for(int j=0;j<3;j++)center[l]-=u->L[j]*a[j][l];
      long long r=(long long)v->L[l]-u->L[l];
      for(int j=0;j<3;j++)r+=(long long)D[l][j]*p->R[j];
      if(r<INT_MIN||r>INT_MAX){bad=1;break;}key.R[l]=(int)r;
    }
    for(int x=0;x<7&&!bad;x++)if(u->dst[x]>=0)
      for(int y=0;y<7&&!bad;y++)if(v->dst[y]>=0){
        key.mu=u->dst[x];key.nu=v->dst[y];
        const CRPA_Pair *p2=bsearch(&key,pair,(size_t)np,sizeof(*pair),spatial_paircmp);
        if(!p2){bad=1;break;}
        const double *dst=CRPA_ReciprocalCenter(table,(int)(p2-pair));
        double d[3];
        if(!dst){bad=1;break;}
        for(int l=0;l<3;l++)d[l]=center[l]-dst[l];
        for(int l=0;l<3;l++){
          double v=sdot(d,b[l])/(2*acos(-1.0));
          double scale=1+fabs(sdot(center,b[l]))/(2*acos(-1.0))+fabs(sdot(dst,b[l]))/(2*acos(-1.0));
          if(!isfinite(v)||fabs(v)>64*DBL_EPSILON*scale)bad=1;
        }
      }
  }
  return agreed(comm,bad);
}
static int spatial_kindex(const CRPA_SpatialOp *op,const int dims[3],
                          const double origin[3],const double k[3])
{
  int j[3];
  for(int l=0;l<3;l++){
    double x=-origin[l];
    for(int h=0;h<3;h++)x+=op->Q[l][h]*k[h];
    if(sinteger(remainder(x,1.0)*dims[l],j+l))return -1;
  }
  return symmetry_index(dims,j);
}
static void spatial_coeff(const CRPA_AORotation *rot,int nao,int nb,
    const double k[3],const int shift[3],const dcomplex *C,dcomplex *out)
{
  memset(out,0,(size_t)nao*nb*sizeof(*out));
  for(int i=0;i<nao;i++){
    double x=0;
    for(int l=0;l<3;l++)x-=k[l]*((double)rot[i].L[l]-(shift?shift[l]:0));
    dcomplex ph=sphase(x);
    for(int h=0;h<7;h++)if(rot[i].dst[h]>=0){
      dcomplex z={ph.r*rot[i].coef[h],ph.i*rot[i].coef[h]};
      for(int n=0;n<nb;n++)sadd(out+rot[i].dst[h]+(size_t)n*nao,smul(z,C[i+(size_t)n*nao]));
    }
  }
}
/* Only arithmetic roundoff is allowed here, not a spectral or target
   weight tolerance. The exact spectral groups below are never merged. */
static int sclose(dcomplex a,dcomplex b,double scale,int n)
{
  double d=hypot(a.r-b.r,a.i-b.i);
  return isfinite(d)&&isfinite(scale)&&d<=64*DBL_EPSILON*(double)n*fmax(DBL_MIN,scale);
}
static int same_spectral(const CRPA_State *a,int n,const CRPA_State *b,int m,int constrained)
{
  return a->E[n]==b->E[m]&&a->f[n]==b->f[m]&&a->df[n]==b->df[m]&&
         (!constrained||a->d[n]==b->d[m]);
}
static int spatial_ks(const CRPA_State *a,const CRPA_State *b,
    const dcomplex *T,int constrained,int *work)
{
  int na=a->nao,nb=a->nb,*seen=work,*left=work+nb,*right=work+2*nb;
  memset(seen,0,(size_t)nb*sizeof(*seen));
  for(int n=0;n<nb;n++)if(a->E[n]!=b->E[n])return 1;
  for(int n=0;n<nb;n++)if(!seen[n]){
    int nl=0,nr=0;
    for(int m=n;m<nb;m++)if(same_spectral(a,n,a,m,constrained)){left[nl++]=m;seen[m]=1;}
    for(int m=0;m<nb;m++)if(same_spectral(a,n,b,m,constrained))right[nr++]=m;
    if(nl!=nr)return 1;
    if(nl==1){
      const dcomplex *u=T+(size_t)left[0]*na,*v=b->C+(size_t)right[0]*na;
      int p=0;double scale=0;
      for(int i=0;i<na;i++){
        double x=hypot(v[i].r,v[i].i);
        if(x>scale){p=i;scale=x;}
      }
      double um=hypot(u[p].r,u[p].i);
      if(!(scale>0)||!(um>0)||!sclose((dcomplex){um,0},(dcomplex){scale,0},scale,na+nb))return 1;
      dcomplex ph=smul((dcomplex){u[p].r/um,u[p].i/um},
                      (dcomplex){v[p].r/scale,-v[p].i/scale});
      for(int i=0;i<na;i++)if(!sclose(u[i],smul(ph,v[i]),scale,na+nb))return 1;
      continue;
    }
    double scale=0;
    for(int i=0;i<na;i++){
      double x=0,y=0;
      for(int h=0;h<nl;h++){
        dcomplex u=T[i+(size_t)left[h]*na],v=b->C[i+(size_t)right[h]*na];
        x+=u.r*u.r+u.i*u.i;y+=v.r*v.r+v.i*v.i;
      }
      scale=fmax(scale,fmax(x,y));
    }
    for(int j=0;j<na;j++)for(int i=j;i<na;i++){
      dcomplex x={0},y={0};
      for(int h=0;h<nl;h++){
        const dcomplex *u=T+(size_t)left[h]*na,*v=b->C+(size_t)right[h]*na;
        sadd(&x,smul(u[i],sconj(u[j])));sadd(&y,smul(v[i],sconj(v[j])));
      }
      if(!sclose(x,y,scale,na+nb))return 1;
    }
  }
  return 0;
}
static int spatial_cwf(const CRPA_State *b,const dcomplex *T,dcomplex *U,
                        dcomplex *gram,int *pivot,int solve)
{
  int na=b->nao,nw=b->nw,info=0;
  if(solve){
    for(int j=0;j<nw;j++)for(int i=0;i<nw;i++){
      dcomplex x={0},y={0};
      for(int k=0;k<na;k++){
        dcomplex c=sconj(b->A[k+(size_t)i*na]);
        sadd(&x,smul(c,b->A[k+(size_t)j*na]));sadd(&y,smul(c,T[k+(size_t)j*na]));
      }
      gram[i+(size_t)j*nw]=x;U[i+(size_t)j*nw]=y;
    }
    F77_NAME(zgesv,ZGESV)(&nw,&nw,gram,&nw,pivot,U,&nw,&info);
    if(info)return 1;
    for(int j=0;j<nw;j++)for(int i=0;i<nw;i++){
      dcomplex x={0};
      for(int k=0;k<nw;k++)sadd(&x,smul(sconj(U[k+(size_t)i*nw]),U[k+(size_t)j*nw]));
      if(!sclose(x,(dcomplex){i==j,0},1,na+nw))return 1;
    }
  }
  for(int j=0;j<nw;j++){
    double scale=0;
    for(int i=0;i<na;i++)scale=fmax(scale,hypot(T[i+(size_t)j*na].r,T[i+(size_t)j*na].i));
    for(int i=0;i<na;i++){
      dcomplex x={0};
      for(int k=0;k<nw;k++)sadd(&x,smul(b->A[i+(size_t)k*na],U[k+(size_t)j*nw]));
      if(!sclose(x,T[i+(size_t)j*na],scale,na+nw))return 1;
    }
  }
  return 0;
}
static int spatial_electronic(MPI_Comm comm,CRPA_SpatialOp *op,
    const CRPA_State *state,int nk,const int dims[3],const CRPA_AORotation *rot,
    const int shift[3],int constrained)
{
  int rank,nr,bad=0,na=state[0].nao,nb=state[0].nb,nw=state[0].nw;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if((long long)2*nw*nw>INT_MAX)return 1;
  int *work=malloc((size_t)3*nb*sizeof(*work)),*pivot=malloc((size_t)nw*sizeof(*pivot));
  unsigned char *seen=calloc((size_t)nk,1);
  dcomplex *T=malloc((size_t)na*(nb>nw?nb:nw)*sizeof(*T)),
           *gram=malloc((size_t)nw*nw*sizeof(*gram));
  op->kmap=malloc((size_t)nk*sizeof(*op->kmap));op->U=malloc((size_t)nw*nw*sizeof(*op->U));
  bad=!work||!pivot||!T||!gram||!op->kmap||!op->U||!seen;
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int k=0;k<nk;k++){
    int j=spatial_kindex(op,dims,state[0].k,state[k].k);
    if(j<0||seen[j]){bad=1;break;}seen[j]=1;op->kmap[k]=j;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  const CRPA_State *b=state+op->kmap[0];
  if(agreed(comm,!state[0].A||!b->A||b->nao!=na||b->nw!=nw)){bad=1;goto done;}
  spatial_coeff(rot,na,nw,b->k,shift,state[0].A,T);
  bad=spatial_cwf(b,T,op->U,gram,pivot,1);
  if(agreed(comm,bad)){bad=1;goto done;}
  /* Root-independent common sewing matrix and exact spectral contract. */
  if(MPI_Bcast(op->U,2*nw*nw,MPI_DOUBLE,0,comm)!=MPI_SUCCESS){bad=1;goto done;}
  for(long long kk=rank;kk<nk&&!bad;kk+=nr){
    const CRPA_State *a=state+kk,*b=state+op->kmap[kk];
    if(a->nao!=na||b->nao!=na||a->nb!=nb||b->nb!=nb||a->nw!=nw||b->nw!=nw||
       a->weight!=b->weight||!a->C||!b->C||!a->A||!b->A||
       !a->E||!b->E||!a->f||!b->f||!a->df||!b->df||
       (constrained&&(!a->d||!b->d))){bad=1;break;}
    for(int n=0;n<nb;n++)if(a->E[n]!=b->E[n]){bad=1;break;}
    if(bad)break;
    spatial_coeff(rot,na,nb,b->k,NULL,a->C,T);
    if(spatial_ks(a,b,T,constrained,work)){bad=1;break;}
    spatial_coeff(rot,na,nw,b->k,shift,a->A,T);
    if(spatial_cwf(b,T,op->U,gram,pivot,0))bad=1;
  }
  bad=agreed(comm,bad);
done:
  free(work);free(pivot);free(T);free(gram);free(seen);
  if(bad){free(op->kmap);free(op->U);op->kmap=NULL;op->U=NULL;}
  return bad;
}
static void spatial_free(CRPA_Spatial *s)
{
  for(int i=0;i<s->n;i++){free(s->op[i].U);free(s->op[i].kmap);}
  free(s->op);memset(s,0,sizeof(*s));
}
#ifdef CRPA_OPENMX
/* Private real-space H/S group average and full-band electronic capture.
   Ordinary OpenMX CWF data and SCF matrices are never overwritten. */
typedef struct {
  CRPA_AORotation *rot;
  int D[3][3],shift[3];
} CRPA_CovariantOp;

static int hs_compare(const void *va,const void *vb)
{
  const CRPA_HSElement *a=va,*b=vb;
  if(a->mu!=b->mu)return a->mu<b->mu?-1:1;
  if(a->nu!=b->nu)return a->nu<b->nu?-1:1;
  for(int i=0;i<3;i++)if(a->R[i]!=b->R[i])return a->R[i]<b->R[i]?-1:1;
  return 0;
}
static void cov_gemm(CBLAS_TRANSPOSE ta,CBLAS_TRANSPOSE tb,int m,int n,int k,
    const dcomplex *a,int lda,const dcomplex *b,int ldb,dcomplex *c,int ldc)
{
  const dcomplex one={1,0},zero={0,0};
  cblas_zgemm(CblasColMajor,ta,tb,m,n,k,&one,a,lda,b,ldb,&zero,c,ldc);
}
static int cov_group_closed(const CRPA_Spatial *sp)
{
  for(int i=0;i<sp->n;i++)for(int j=0;j<sp->n;j++){
    int Q[3][3],identity=1;
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){
      long long z=0;
      for(int h=0;h<3;h++)z+=(long long)sp->op[i].Q[a][h]*sp->op[j].Q[h][b];
      if(z<INT_MIN||z>INT_MAX)return 1;
      Q[a][b]=(int)z;identity&=(z==(a==b));
    }
    if(identity)continue;
    int found=0;for(int h=0;h<sp->n;h++)found|=!memcmp(Q,sp->op[h].Q,sizeof(Q));
    if(!found)return 1;
  }
  return 0;
}
static int cov_average(int n,const CRPA_HSElement *raw,CRPA_HSElement *hs,
     const CRPA_Spatial *sp,const CRPA_CovariantOp *op,double *dh,double *ds)
{
  double inv=1.0/(sp->n+1);
  for(int i=0;i<n;i++){
    hs[i]=raw[i];hs[i].h*=inv;hs[i].s*=inv;
    if(i&&!hs_compare(raw+i-1,raw+i))return 1;
  }
  for(int g=0;g<sp->n;g++)for(int i=0;i<n;i++){
    const CRPA_HSElement *p=raw+i;
    if(p->h==0&&p->s==0)continue;
    const CRPA_AORotation *u=op[g].rot+p->mu,*v=op[g].rot+p->nu;
    CRPA_HSElement key={0};
    for(int l=0;l<3;l++){
      long long r=(long long)v->L[l]-u->L[l];
      for(int j=0;j<3;j++)r+=(long long)op[g].D[l][j]*p->R[j];
      if(r<INT_MIN||r>INT_MAX)return 1;key.R[l]=(int)r;
    }
    for(int x=0;x<7;x++)if(u->dst[x]>=0)for(int y=0;y<7;y++)if(v->dst[y]>=0){
      double w=inv*u->coef[x]*v->coef[y];
      if(w==0)continue;
      key.mu=u->dst[x];key.nu=v->dst[y];
      CRPA_HSElement *q=bsearch(&key,hs,(size_t)n,sizeof(*hs),hs_compare);
      if(!q)return 1;
      q->h+=w*p->h;q->s+=w*p->s;
    }
  }
  /* Hermitize only the private averaged arrays. */
  *dh=*ds=0;
  for(int i=0;i<n;i++){
    CRPA_HSElement key={0};key.mu=hs[i].nu;key.nu=hs[i].mu;
    for(int l=0;l<3;l++){if(hs[i].R[l]==INT_MIN)return 1;key.R[l]=-hs[i].R[l];}
    CRPA_HSElement *q=bsearch(&key,hs,(size_t)n,sizeof(*hs),hs_compare);
    if(!q)return 1;
    if(q>=hs+i){double h=0.5*(hs[i].h+q->h),s=0.5*(hs[i].s+q->s);hs[i].h=q->h=h;hs[i].s=q->s=s;}
    *dh=fmax(*dh,fabs(hs[i].h-raw[i].h));*ds=fmax(*ds,fabs(hs[i].s-raw[i].s));
  }
  return 0;
}
static int cov_root(int *p,int i)
{
  while(p[i]!=i){p[i]=p[p[i]];i=p[i];}return i;
}
/* A symmetry-connected spectral subspace may be reducible. Estimate
   arithmetic uncertainty in the S-orthonormal eigenbasis, then distinguish
   numerical leakage between resolved eigenvalues from a genuine multiplet.
   No physical energy-window tolerance is introduced. */
static int cov_degenerate(int n,int k,const double kv[3],const CRPA_Spatial *sp,
    const CRPA_CovariantOp *op,const dcomplex *H,const dcomplex *S,dcomplex *C,double *E,
    dcomplex *T,dcomplex *tmp,dcomplex *V,int *parent,double *work)
{
  double eps=64*DBL_EPSILON*(2.0*n),scale=1,res=0;
  for(int i=0;i<n;i++){parent[i]=i;scale=fmax(scale,fabs(E[i]));}
  /* C^H (H C - S C diag(E)) is the residual in energy units. */
  cov_gemm(CblasNoTrans,CblasNoTrans,n,n,n,H,n,C,n,T,n);
  cov_gemm(CblasNoTrans,CblasNoTrans,n,n,n,S,n,C,n,tmp,n);
  for(int j=0;j<n;j++)for(int i=0;i<n;i++){
    size_t z=i+(size_t)j*n;
    T[z].r-=tmp[z].r*E[j];T[z].i-=tmp[z].i*E[j];
  }
  cov_gemm(CblasConjTrans,CblasNoTrans,n,n,n,C,n,T,n,V,n);
  for(int i=0;i<n;i++){
    double row=0;for(int j=0;j<n;j++)row+=hypot(V[i+(size_t)j*n].r,V[i+(size_t)j*n].i);
    if(!isfinite(row))return 1;
    res=fmax(res,row);
  }
  double bound=eps*scale+res;
  if(!isfinite(bound))return 1;
  for(int g=0;g<sp->n;g++)if(sp->op[g].kmap[k]==k){
    spatial_coeff(op[g].rot,n,n,kv,NULL,C,T);
    cov_gemm(CblasNoTrans,CblasNoTrans,n,n,n,S,n,T,n,tmp,n);
    cov_gemm(CblasConjTrans,CblasNoTrans,n,n,n,C,n,tmp,n,V,n);
    for(int j=0;j<n;j++)for(int i=0;i<j;i++){
      double amp=fmax(hypot(V[i+(size_t)j*n].r,V[i+(size_t)j*n].i),
                      hypot(V[j+(size_t)i*n].r,V[j+(size_t)i*n].i));
      double gap=fabs(E[i]-E[j]);
      if(!isfinite(amp)||amp*gap>bound){
        fprintf(stderr,"[cRPA] cov_degenerate k=%d op=%d bands=%d,%d gap=%.17g coupling=%.17g residual_bound=%.17g\n",
                k,g,i+1,j+1,gap,amp,bound);return 1;
      }
      if(amp>eps&&gap<=bound){
        int a=cov_root(parent,i),b=cov_root(parent,j);
        if(a!=b)parent[a]=b;
      }
    }
  }
  for(int i=0;i<n;i++)parent[i]=cov_root(parent,i);
  memcpy(work,E,(size_t)n*sizeof(*E));
  for(int r=0;r<n;r++)if(parent[r]==r){
    int first=n,last=-1,count=0;double sum=0;
    for(int i=0;i<n;i++)if(parent[i]==r){if(i<first)first=i;last=i;count++;sum+=E[i];}
    if(count<=1)continue;
    if(E[last]-E[first]>bound){
      fprintf(stderr,"[cRPA] cov_degenerate k=%d connected bands=%d..%d span=%.17g residual_bound=%.17g\n",
              k,first+1,last+1,E[last]-E[first],bound);return 1;
    }
    double mean=sum/count;
    for(int i=0;i<n;i++)if(parent[i]==r)work[i]=mean;
  }
  /* Keep eigenvectors paired with their energies if a reducible multiplet
     originally occupied noncontiguous columns. Exact equal energies then
     form the contiguous block consumed by cov_projector. */
  memcpy(E,work,(size_t)n*sizeof(*E));
  for(int i=1;i<n;i++)for(int j=i;j>0&&E[j]<E[j-1];j--){
    double e=E[j];E[j]=E[j-1];E[j-1]=e;
    for(int a=0;a<n;a++){
      dcomplex z=C[a+(size_t)j*n];
      C[a+(size_t)j*n]=C[a+(size_t)(j-1)*n];C[a+(size_t)(j-1)*n]=z;
    }
  }
  return 0;
}
static int cov_polar(int n,int nw,const dcomplex *S,const dcomplex *C,
    const dcomplex *guide,const double *E,double (*weight)(void *,int,double),void *ctx,
    dcomplex *U,dcomplex *M,dcomplex *left,dcomplex *vh,double *sv,double *superb)
{
  cov_gemm(CblasNoTrans,CblasNoTrans,n,nw,n,S,n,guide,n,left,n);
  cov_gemm(CblasConjTrans,CblasNoTrans,n,nw,n,C,n,left,n,M,n);
  for(int i=0;i<n;i++){
    double w=weight(ctx,i,E[i]);if(!isfinite(w)||w<0){fprintf(stderr,"[cRPA] cov_polar invalid weight band=%d w=%.17g\n",i+1,w);return 1;}
    /* A band-index window must not split an exact multiplet. */
    if(i&&E[i]==E[i-1]&&w!=weight(ctx,i-1,E[i-1])){fprintf(stderr,"[cRPA] cov_polar window splits bands %d,%d E=%.17g\n",i,i+1,E[i]);return 1;}
    for(int j=0;j<nw;j++){M[i+(size_t)j*n].r*=w;M[i+(size_t)j*n].i*=w;}
  }
  int info=LAPACKE_zgesvd(LAPACK_COL_MAJOR,'S','A',n,nw,
      (lapack_complex_double*)M,n,sv,(lapack_complex_double*)left,n,
      (lapack_complex_double*)vh,nw,superb);
  if(info){fprintf(stderr,"[cRPA] cov_polar ZGESVD INFO=%d\n",info);return 1;}
  if(!isfinite(sv[nw-1])||sv[nw-1]<=64*DBL_EPSILON*n*sv[0]){fprintf(stderr,"[cRPA] cov_polar rank deficient smin=%.17g smax=%.17g\n",sv[nw-1],sv[0]);return 1;}
  cov_gemm(CblasNoTrans,CblasNoTrans,n,nw,nw,left,n,vh,nw,U,n);
  return 0;
}
static int cov_projector(int n,int nw,const double *E,dcomplex *C,dcomplex *U,
    dcomplex *D,dcomplex *T,dcomplex *W,double *eval)
{
  /* D_B is restricted to the exactly identical energies produced above,
     or already identical in the original full eigensystem. */
  for(int first=0;first<n;){
    int m=1;while(first+m<n&&E[first+m]==E[first])m++;
    if(m>1){
      cov_gemm(CblasNoTrans,CblasConjTrans,m,m,nw,U+first,n,U+first,n,D,m);
      int info=LAPACKE_zheevd(LAPACK_COL_MAJOR,'V','L',m,(lapack_complex_double*)D,m,eval);
      if(info){fprintf(stderr,"[cRPA] cov_projector ZHEEVD INFO=%d bands=%d..%d\n",info,first+1,first+m);return 1;}
      cov_gemm(CblasNoTrans,CblasNoTrans,n,m,m,C+(size_t)first*n,n,D,m,T,n);
      cov_gemm(CblasConjTrans,CblasNoTrans,m,nw,m,D,m,U+first,n,W,m);
      memcpy(C+(size_t)first*n,T,(size_t)n*m*sizeof(*C));
      for(int j=0;j<nw;j++)memcpy(U+first+(size_t)j*n,W+(size_t)j*m,(size_t)m*sizeof(*U));
    }
    first+=m;
  }
  return 0;
}
int CRPA_CovariantMesh(MPI_Comm comm,int root,int nao,int nw,const int dims[3],
    const double origin[3],const CRPA_AO *ao,const double a[3][3],const double b[3][3],
    int n,const CRPA_HSElement *input,const dcomplex *guide,int nphi,
    double mu,double beta,double (*weight)(void *,int,double),void *ctx,int distribute_c,CRPA_Capture *cap)
{
  int rank,nr,nk=1,bad=0,nlat=0,nrep=0,allocated=0;
  CRPA_Spatial *sp=calloc(1,sizeof(*sp));CRPA_CovariantOp op[48]={{0}};
  CRPA_SpatialOp lattice[48];CRPA_HSElement *raw=NULL,*hs=NULL;
  int *owner=NULL,*which=NULL,*parent=NULL,*pivot=NULL;
  dcomplex *H=NULL,*S=NULL,*C=NULL,*T=NULL,*tmp=NULL,*V=NULL,
      *U=NULL,*M=NULL,*left=NULL,*vh=NULL,*A=NULL,*U2=NULL,*C2=NULL,*gram=NULL;
  double *E=NULL,*sv=NULL,*superb=NULL,*eval=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(!sp||!cap||cap->state||nao<=0||nw<=0||nw>nao||n<=0||!weight||!guide||!input||!ao)bad=1;
  for(int l=0;l<3&&!bad;l++){if(dims[l]<=0||nk>INT_MAX/dims[l])bad=1;else nk*=dims[l];}
  if(!bad&&((size_t)nao>SIZE_MAX/sizeof(dcomplex)/(size_t)nao/48||(long long)2*nw*nw>INT_MAX))bad=1;
  if(agreed(comm,bad)){bad=1;goto done;}
  size_t nn=(size_t)nao*nao,nwsize=(size_t)nao*nw,ww=(size_t)nw*nw;
  sp->nk=nk;sp->nw=nw;sp->op=calloc(48,sizeof(*sp->op));
  raw=malloc((size_t)n*sizeof(*raw));hs=malloc((size_t)n*sizeof(*hs));
  owner=malloc((size_t)nk*sizeof(*owner));which=malloc((size_t)nk*sizeof(*which));
  parent=malloc((size_t)nao*sizeof(*parent));pivot=malloc((size_t)nw*sizeof(*pivot));
  H=malloc(nn*sizeof(*H));S=malloc(nn*sizeof(*S));C=malloc(nn*sizeof(*C));
  T=malloc(nn*sizeof(*T));tmp=malloc(nn*sizeof(*tmp));V=malloc(48*nn*sizeof(*V));
  U=malloc(nwsize*sizeof(*U));M=malloc(nwsize*sizeof(*M));left=malloc(nwsize*sizeof(*left));
  vh=malloc(ww*sizeof(*vh));A=malloc(nwsize*sizeof(*A));U2=malloc(nwsize*sizeof(*U2));
  C2=malloc(nn*sizeof(*C2));gram=malloc(ww*sizeof(*gram));
  E=malloc((size_t)nao*sizeof(*E));eval=malloc((size_t)nao*sizeof(*eval));
  sv=malloc((size_t)nw*sizeof(*sv));superb=malloc((size_t)nw*sizeof(*superb));
  bad=!sp->op||!raw||!hs||!owner||!which||!parent||!pivot||!H||!S||!C||!T||!tmp||!V||
      !U||!M||!left||!vh||!A||!U2||!C2||!gram||!E||!eval||!sv||!superb||
      spatial_lattice(a,b,lattice,&nlat);
  if(agreed(comm,bad)){bad=1;goto done;}
  memcpy(raw,input,(size_t)n*sizeof(*raw));qsort(raw,(size_t)n,sizeof(*raw),hs_compare);
  for(int i=0;i<n;i++)if(raw[i].mu<0||raw[i].mu>=nao||raw[i].nu<0||raw[i].nu>=nao||
     !isfinite(raw[i].h)||!isfinite(raw[i].s))bad=1;
  if(agreed(comm,bad)){bad=1;goto done;}
  /* Select operations fixing the reference atom (symmorphic subgroup).
     Guide sewing comes from the actual linear AO guide columns. */
  CRPA_State guide_state={0};guide_state.nao=nao;guide_state.nw=nw;guide_state.A=guide;
  for(int g=0;g<nlat;g++){
    CRPA_SpatialOp cand=lattice[g];CRPA_CovariantOp *co=op+sp->n;
    double harm[4][7][7],zero[3]={0};
    co->rot=malloc((size_t)nao*sizeof(*co->rot));
    if(agreed(comm,!co->rot)){bad=1;goto done;}
    int fail=spatial_harmonics(&cand,nphi,harm)||
       spatial_geometry(ao,nao,a,b,&cand,harm,0,co->rot,co->shift,co->D,0);
    if(!fail){
      cand.U=malloc(ww*sizeof(*cand.U));cand.kmap=malloc((size_t)nk*sizeof(*cand.kmap));
      if(!cand.U||!cand.kmap)fail=1;
    }
    if(!fail){
      spatial_coeff(co->rot,nao,nw,zero,co->shift,guide,T);
      fail=spatial_cwf(&guide_state,T,cand.U,gram,pivot,1);
    }
    if(!fail){
      memset(owner,0,(size_t)nk*sizeof(*owner));
      for(int k=0;k<nk;k++){
        double kv[3]={origin[0]+(double)(k/dims[2]/dims[1])/dims[0],
          origin[1]+(double)(k/dims[2]%dims[1])/dims[1],origin[2]+(double)(k%dims[2])/dims[2]};
        int j=spatial_kindex(&cand,dims,origin,kv);
        if(j<0||owner[j]){fail=1;break;}owner[j]=1;cand.kmap[k]=j;
      }
    }
    if(agreed(comm,fail)){free(cand.U);free(cand.kmap);free(co->rot);co->rot=NULL;continue;}
    if(MPI_Bcast(cand.U,2*nw*nw,MPI_DOUBLE,root,comm)!=MPI_SUCCESS){free(cand.U);free(cand.kmap);bad=1;goto done;}
    sp->op[sp->n++]=cand;
  }
  double dh=0,ds=0;
  bad=!sp->n||cov_group_closed(sp)||cov_average(n,raw,hs,sp,op,&dh,&ds);
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int k=0;k<nk;k++)owner[k]=-1;
  for(int k=0;k<nk;k++)if(owner[k]<0){
    owner[k]=k;which[k]=-1;nrep++;
    for(int g=0;g<sp->n;g++){
      int j=sp->op[g].kmap[k];
      if(owner[j]<0){owner[j]=k;which[j]=g;}
      else if(owner[j]!=k)bad=1;
    }
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  if(rank==root){printf("[cRPA] Covariant capture: %d operations, %d/%d k representatives, max |dH| %.6g Ha |dS| %.6g\n",
      sp->n+1,nrep,nk,dh,ds);fflush(stdout);}
  if(distribute_c?CRPA_CaptureAllocPanels(comm,nk,nao,nao,nw,cap):
                  CRPA_CaptureAllocShared(comm,nk,nao,nao,nw,cap)){
    if(rank==root)fprintf(stderr,"[cRPA] Covariant capture allocation failed nk=%d\n",nk);
    bad=1;goto done;
  }
  allocated=1;
  int job=0;
  for(int k=0;k<nk&&!bad;k++)if(owner[k]==k){
    if(job++%nr!=rank)continue;
    double kv[3]={origin[0]+(double)(k/dims[2]/dims[1])/dims[0],
          origin[1]+(double)(k/dims[2]%dims[1])/dims[1],origin[2]+(double)(k%dims[2])/dims[2]};
    memset(H,0,nn*sizeof(*H));memset(S,0,nn*sizeof(*S));
    for(int i=0;i<n;i++){
      double x=0;for(int l=0;l<3;l++)x+=kv[l]*hs[i].R[l];
      dcomplex z=sphase(x);size_t j=hs[i].mu+(size_t)hs[i].nu*nao;
      H[j].r+=z.r*hs[i].h;H[j].i+=z.i*hs[i].h;S[j].r+=z.r*hs[i].s;S[j].i+=z.i*hs[i].s;
    }
    memcpy(C,H,nn*sizeof(*C));memcpy(tmp,S,nn*sizeof(*tmp));
    int info=LAPACKE_zhegvd(LAPACK_COL_MAJOR,1,'V','L',nao,
       (lapack_complex_double*)C,nao,(lapack_complex_double*)tmp,nao,E);
    const char *stage=NULL;
    if(info)stage="ZHEGVD";
    else if(cov_degenerate(nao,k,kv,sp,op,H,S,C,E,T,tmp,V,parent,eval))stage="cov_degenerate";
    else if(cov_polar(nao,nw,S,C,guide,E,weight,ctx,U,M,left,vh,sv,superb))stage="cov_polar";
    else if(cov_projector(nao,nw,E,C,U,H,T,M,eval))stage="cov_projector";
    if(stage){
      fprintf(stderr,"[cRPA] Covariant %s failed rank=%d k=%d (%.12g %.12g %.12g) ZHEGVD_INFO=%d\n",
              stage,rank,k,kv[0],kv[1],kv[2],info);
      fflush(stderr);bad=1;break;
    }
    /* One owner writes the entire star; no additional eigensolves. */
    for(int g=-1;g<sp->n&&!bad;g++){
      int j=g<0?k:sp->op[g].kmap[k];
      if(which[j]!=g||owner[j]!=k)continue;
      double kp[3]={origin[0]+(double)(j/dims[2]/dims[1])/dims[0],
        origin[1]+(double)(j/dims[2]%dims[1])/dims[1],origin[2]+(double)(j%dims[2])/dims[2]};
      if(g<0){memcpy(C2,C,nn*sizeof(*C));memcpy(U2,U,nwsize*sizeof(*U));}
      else{
        spatial_coeff(op[g].rot,nao,nao,kp,NULL,C,C2);
        cov_gemm(CblasNoTrans,CblasConjTrans,nao,nw,nw,U,nao,sp->op[g].U,nw,U2,nao);
        double x=0;for(int l=0;l<3;l++)x+=kp[l]*op[g].shift[l];
        dcomplex ph=sphase(x);for(size_t t=0;t<nwsize;t++)U2[t]=smul(U2[t],ph);
      }
      cov_gemm(CblasNoTrans,CblasNoTrans,nao,nw,nao,C2,nao,U2,nao,A,nao);
      CRPA_LocalMatrix cv={C2,nao,nao,nao,1,1,0,0,1,1};
      CRPA_LocalMatrix av={A,nao,nw,nao,1,1,0,0,1,1};
      CRPA_LocalMatrix uv={U2,nao,nw,nao,1,1,0,0,1,1};
      bad=CRPA_CaptureK(cap,j,1,kp,E,1.0/nk,cv,av,uv);
      if(bad)fprintf(stderr,"[cRPA] Covariant CaptureK failed rank=%d representative=%d k=%d\n",rank,k,j);
    }
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  if(CRPA_CaptureFinish(comm,cap,mu,beta)){if(rank==root)fprintf(stderr,"[cRPA] Covariant CaptureFinish failed nk=%d\n",nk);bad=1;goto done;}
  cap->generated=sp;sp=NULL;
done:
  for(int g=0;g<48;g++)free(op[g].rot);
  CRPA_SpatialRelease(sp);
  free(raw);free(hs);free(owner);free(which);free(parent);free(pivot);
  free(H);free(S);free(C);free(T);free(tmp);free(V);free(U);free(M);free(left);
  free(vh);free(A);free(U2);free(C2);free(gram);free(E);free(sv);free(superb);free(eval);
  if(bad&&allocated)CRPA_CaptureFree(cap);
  return bad;
}
#endif

static int spatial_create(MPI_Comm comm,const CRPA_Options *opt,
    const CRPA_State *state,const int dims[3],const CRPA_AO *ao,int nao,
    const double a[3][3],const double b[3][3],const CRPA_EwaldOptions *e,
    CRPA_Spatial *out)
{
  int np=0,bad=0,nphi=e->ft_nphi,nlat=0,angular=0,geometry=0,electronic=0,rank;
  int same_center=1;CRPA_SpatialOp lattice[48];
  const CRPA_Spatial *gen=NULL;
  if(opt->symmetry==CRPA_SYMMETRY_COVARIANT){
    for(int i=0;i<2;i++)if(opt->generated[i]&&opt->generated[i]->nk==opt->nk)gen=opt->generated[i];
    if(!gen||gen->nw!=opt->nw)return 1;
  }
  CRPA_Pair *pair=NULL;CRPA_AORotation *rot=NULL;
  MPI_Comm_rank(comm,&rank);
  if(nphi<=0||!e->table||!CRPA_ReciprocalExchange(e->table))return 1;
  for(int i=0;i<nao;i++)if(ao[i].atom<=0||ao[i].ell<0||ao[i].ell>3)return 1;
  out->nw=opt->nw;out->nk=opt->nk;
  out->op=calloc(48,sizeof(*out->op));rot=malloc((size_t)nao*sizeof(*rot));
  bad=!out->op||!rot||CRPA_BuildPairs(nao,ao,a,b,&np,&pair)||
      spatial_lattice(a,b,lattice,&nlat);
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int ip=0;ip<np&&same_center;ip++)for(int l=0;l<3;l++)
    if(ao[pair[ip].nu].tau[l]+pair[ip].shift[l]!=ao[pair[ip].mu].tau[l])same_center=0;
  for(int h=0;h<nlat;h++){
    double H[4][7][7];
    CRPA_SpatialOp candidate=lattice[h];
    int invalid=spatial_harmonics(&candidate,nphi,H);
    if(!invalid&&!same_center&&!CRPA_ReciprocalCovariant(e->table))invalid=!CRPA_AngularClosed(e,candidate.O);
    if(agreed(comm,invalid))continue;
    angular++;
    for(int target=0;target<nao;target++)if(ao[target].orb==0&&ao[target].species==ao[0].species){
      CRPA_SpatialOp op=candidate;int shift[3]={0},D[3][3];
      invalid=spatial_geometry(ao,nao,a,b,&op,H,target,rot,shift,D,0);
      if(agreed(comm,invalid))continue;
      geometry++;
      if(gen){
        const CRPA_SpatialOp *src=NULL;
        for(int i=0;i<gen->n;i++)if(!memcmp(op.Q,gen->op[i].Q,sizeof(op.Q))&&
             !memcmp(op.t,gen->op[i].t,sizeof(op.t))){src=gen->op+i;break;}
        if(!src)continue;
        size_t ww=(size_t)gen->nw*gen->nw;
        op.U=malloc(ww*sizeof(*op.U));op.kmap=malloc((size_t)gen->nk*sizeof(*op.kmap));
        if(agreed(comm,!op.U||!op.kmap)){free(op.U);free(op.kmap);bad=1;goto done;}
        memcpy(op.U,src->U,ww*sizeof(*op.U));memcpy(op.kmap,src->kmap,(size_t)gen->nk*sizeof(*op.kmap));
      }else if(spatial_electronic(comm,&op,state,opt->nk,dims,rot,shift,opt->constrained))continue;
      electronic++;
      if(spatial_pairs(comm,&op,rot,D,a,b,np,pair,e->table)){
        free(op.U);free(op.kmap);continue;
      }
      out->op[out->n++]=op;break;
    }
  }
  if(rank==opt->root){
    printf("[cRPA] Spatial candidates: lattice %d angular %d geometry %d electronic %d accepted %d (nonidentity)\n",
           nlat,angular,geometry,electronic,out->n);fflush(stdout);
  }
done:
  free(pair);free(rot);if(bad)spatial_free(out);return bad;
}
#include "CRPA_SpinorSymmetry_impl.h"
#ifdef CRPA_OPENMX
#include "CRPA_TRProjection_impl.h"
#endif

/* W(gq)=D W(q) D^H with D_(a,b),(c,d)=conj(U_ac) U_bd.
   A common CWF lattice shift contributes only a cancelling scalar phase. */
void CRPA_SpatialTensor(int nw,const dcomplex *U,const dcomplex *src,dcomplex *dst,dcomplex *tmp,dcomplex *D,int transpose)
{
  int nf=nw*nw;
  for(int d=0;d<nw;d++)for(int c=0;c<nw;c++)
    for(int b=0;b<nw;b++)for(int a=0;a<nw;a++)
      D[a+b*nw+(size_t)(c+d*nw)*nf]=smul(sconj(U[a+(size_t)c*nw]),U[b+(size_t)d*nw]);
  for(int j=0;j<nf;j++)for(int i=0;i<nf;i++){
    dcomplex z={0};
    for(int k=0;k<nf;k++)sadd(&z,smul(D[i+(size_t)k*nf],src[transpose?j+(size_t)k*nf:k+(size_t)j*nf]));
    tmp[i+(size_t)j*nf]=z;
  }
  for(int j=0;j<nf;j++)for(int i=0;i<nf;i++){
    dcomplex z={0};
    for(int k=0;k<nf;k++)sadd(&z,smul(tmp[i+(size_t)k*nf],sconj(D[j+(size_t)k*nf])));
    dst[i+(size_t)j*nf]=z;
  }
}

/* Build a disjoint direct cover; no assumption that the accepted
   operations form a full space group. Only the root enumerates G sets. */
/* Preserve the full G mapping and the screening-subspace membership. */
static int dielectric_gmap(const CRPA_SpatialOp *op,const double q[3],
    const double target[3],int ng,const CRPA_ReciprocalG *G,int nh,
    const CRPA_ReciprocalG *H,int *map,double eps)
{
  if(CRPA_GMap(op,q,target,ng,G,nh,H,map))return 1;
  if(eps>0)for(int i=0;i<ng;i++)
    if(CRPA_ReciprocalInside(G+i,eps)!=CRPA_ReciprocalInside(H+map[i],eps))return 1;
  return 0;
}

/* Time reversal maps K to -K, including the reciprocal shift. */
static int dielectric_tr_pair(const double a[3][3],const double b[3][3],
    const double q[3],const double target[3],double cutoff,double eps)
{
  CRPA_SpatialOp inv={0};CRPA_ReciprocalG *G=NULL,*H=NULL;
  int ng=0,nh=0,*map=NULL,bad=0;
  for(int i=0;i<3;i++){inv.Q[i][i]=-1;inv.O[i][i]=-1;}
  bad=CRPA_ReciprocalList(a,b,q,cutoff,&ng,&G);
  if(!bad)bad=CRPA_ReciprocalList(a,b,target,cutoff,&nh,&H);
  if(!bad){map=malloc((size_t)ng*sizeof(*map));bad=!map;}
  if(!bad)bad=dielectric_gmap(&inv,q,target,ng,G,nh,H,map,eps);
  free(G);free(H);free(map);return bad;
}

static int spatial_qplan(MPI_Comm comm,int root,const CRPA_Spatial *sp,
    int nq,const double (*q)[3],const double *weight,const int dims[3],
    const int (*steps)[3],const double a[3][3],const double b[3][3],
    double cutoff,double eps,int tr,int *reps,int *owner,int *operation,int *nrep)
{
  int rank,bad=0;MPI_Comm_rank(comm,&rank);
  if(rank==root){
    int *keys=malloc((size_t)sp->nk*sizeof(*keys));
    if(!keys)bad=1;
    if(!bad){
      for(int k=0;k<sp->nk;k++)keys[k]=-1;
      for(int i=0;i<nq;i++){
        int k=symmetry_index(dims,steps[i]);
        if(keys[k]>=0){bad=1;break;}keys[k]=i;owner[i]=-1;
      }
    }
    *nrep=0;
    const double zero[3]={0,0,0};
    for(int i=0;!bad&&i<nq;i++)if(owner[i]<0){
      int g0=0,*map=NULL;CRPA_ReciprocalG *G=NULL;
      int job=(*nrep)++;reps[job]=i;owner[i]=job;operation[i]=0;
      if(CRPA_ReciprocalList(a,b,q[i],cutoff,&g0,&G))bad=1;
      if(!bad){map=malloc((size_t)g0*sizeof(*map));if(!map)bad=1;}
      for(int h=0;!bad&&h<=sp->n;h++){
        int j=i;
        if(h){
          int k=spatial_kindex(sp->op+h-1,dims,zero,q[i]);
          if(k<0||(j=keys[k])<0||weight[j]!=weight[i])continue;
          if(owner[j]>=0&&!tr)continue;
          int ng=0;CRPA_ReciprocalG *H=NULL;
          int fail=CRPA_ReciprocalList(a,b,q[j],cutoff,&ng,&H);
          if(!fail)fail=dielectric_gmap(sp->op+h-1,q[i],q[j],g0,G,ng,H,map,eps);
          free(H);if(fail)continue;
        }
        if(owner[j]<0){owner[j]=job;operation[j]=h;}
        if(tr){
          int z[3]={0,0,0};
          int k=symmetry_reverse(symmetry_index(dims,steps[j]),dims,z);
          int jj=keys[k];
          if(jj>=0&&owner[jj]<0&&weight[jj]==weight[i]){
            owner[jj]=job;operation[jj]=-h-1;
          }
        }
      }
      free(G);free(map);
    }
    free(keys);
  }
  if(MPI_Bcast(&bad,1,MPI_INT,root,comm)!=MPI_SUCCESS||bad)return 1;
  if(MPI_Bcast(nrep,1,MPI_INT,root,comm)!=MPI_SUCCESS||
     MPI_Bcast(reps,*nrep,MPI_INT,root,comm)!=MPI_SUCCESS||
     MPI_Bcast(owner,nq,MPI_INT,root,comm)!=MPI_SUCCESS||
     MPI_Bcast(operation,nq,MPI_INT,root,comm)!=MPI_SUCCESS)return 1;
  return 0;
}

/* Balance certified spatial stars by a cheap cost proxy. A larger star
   generally implies a smaller little group and more k representatives.
   No change to representative indices, weights or reconstruction. */
typedef struct {int job,cost;} CRPA_QCost;
static int qcost_compare(const void *aa,const void *bb)
{
  const CRPA_QCost *a=aa,*b=bb;
  if(a->cost!=b->cost)return a->cost>b->cost?-1:1;
  return (a->job>b->job)-(a->job<b->job);
}

static int *spatial_q_assignment(int nq,int nrep,const int *owner,
                                int ngroups,int nr)
{
  if(nrep<ngroups||ngroups<2||!owner)return NULL;
  CRPA_QCost *cost=calloc((size_t)nrep,sizeof(*cost));
  int *assignment=malloc((size_t)nrep*sizeof(*assignment));
  long long *load=calloc((size_t)ngroups,sizeof(*load));
  int *size=malloc((size_t)ngroups*sizeof(*size));
  int bad=!cost||!assignment||!load||!size;
  if(bad)goto done;
  for(int i=0;i<nrep;i++)cost[i].job=i;
  for(int i=0;i<nq;i++){
    if(owner[i]<0||owner[i]>=nrep){bad=1;goto done;}
    cost[owner[i]].cost++;
  }
  for(int g=0;g<ngroups;g++){
    long long first=((long long)g*nr+ngroups-1)/ngroups;
    long long next=((long long)(g+1)*nr+ngroups-1)/ngroups;
    size[g]=(int)(next-first);
    if(size[g]<=0){bad=1;goto done;}
  }
  qsort(cost,(size_t)nrep,sizeof(*cost),qcost_compare);
  for(int i=0;i<nrep;i++){
    int best=0;
    if(cost[i].cost<=0){bad=1;goto done;}
    for(int g=1;g<ngroups;g++)
      if(load[g]*size[best]<load[best]*size[g])best=g;
    assignment[cost[i].job]=best;
    load[best]+=cost[i].cost;
  }
done:
  free(cost);free(load);free(size);
  if(bad){free(assignment);assignment=NULL;}
  return assignment;
}

static int mesh_finite(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nq,const double (*q)[3],const int *map,const double *qweight,
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened,const int dims[3],const int (*steps)[3])
{
  int rank,nr,rr,color,gr,gn,root=opt.root,bad=0,np=0;
  size_t n4,nqout,nout;
  int *localmap=NULL,*tr=NULL,*reps=NULL,*mates=NULL,*keys=NULL,nrep=nq;
  int *sreps=NULL,*owner=NULL,*operation=NULL,*assignment=NULL,use_spatial=0;
  CRPA_Spatial spatial={0};
  dcomplex *star=NULL,*stmp=NULL,*sD=NULL;
  MPI_Comm group=MPI_COMM_NULL,leaders=MPI_COMM_NULL;
  CRPA_Pair *pair=NULL;
  CRPA_CoulombCache *cache=NULL;
  CRPA_AOPrepared prep={0};
  dcomplex *qb=NULL,*qs=NULL,*ab=NULL,*as=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=root<0||root>=nr||ngroups<=0||ngroups>nr||ngroups>nq||
      nq<=0||nR<=0||nfreq<=0||opt.nk<=0||opt.nw<=0||opt.nw>46340||
      nao<=0||!state||!ao||!a||!b||!q||(!map&&(!dims||!steps))||!qweight||!R||
      !orbital||!ewald||!frequency||!isfinite(cutoff)||cutoff<0||
      sizeof(dcomplex)!=2*sizeof(double)||(rank==root&&(!bare||!screened));
  if(agreed(comm,bad))return 1;
  n4=CRPA_OutputCount(&opt);
  if(!n4||n4>SIZE_MAX/(size_t)nfreq/(size_t)nR/sizeof(dcomplex)||
     (opt.output&&!state[0].nspinor&&opt.symmetry!=CRPA_SYMMETRY_NONE&&opt.symmetry!=CRPA_SYMMETRY_COVARIANT)||
     (map&&(size_t)nq>SIZE_MAX/(size_t)opt.nk/sizeof(*map))||
     (!map&&(size_t)opt.nk>SIZE_MAX/sizeof(*localmap)))return 1;
  nqout=n4*nfreq;nout=nqout*nR;
  int dynamic_selected=0;
  if(opt.output)for(int iw=0;iw<nfreq;iw++)
    if(frequency[iw].r!=0||frequency[iw].i!=0)dynamic_selected=1;
  for(int iq=0;iq<nq;iq++){
    if(!isfinite(qweight[iq])||qweight[iq]<0)bad=1;
    for(int l=0;l<3;l++)if(!isfinite(q[iq][l]))bad=1;
    if(!bad&&remainder(q[iq][0],1.0)==0&&remainder(q[iq][1],1.0)==0&&
       remainder(q[iq][2],1.0)==0)bad=1;
  }
  if(agreed(comm,bad))return 1;
  /* Static reciprocal-direct scalar response only. The complete original
     mesh is retained on any unsupported input or gauge. */
  int spinor=state[0].nspinor==2;
  if(spinor&&opt.coeff_panels)return 1;
  int spin_requested=spinor&&opt.symmetry!=CRPA_SYMMETRY_NONE;
  int use_tr=!spinor&&opt.symmetry!=CRPA_SYMMETRY_NONE&&dims&&steps&&!map&&
      opt.solver_block>0&&ewald->reciprocal&&!ewald->reciprocal_cholesky;
  for(int iw=0;iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0)use_tr=0;
  int spatial_requested=use_tr&&(opt.symmetry==CRPA_SYMMETRY_AUTO||
      opt.symmetry==CRPA_SYMMETRY_COVARIANT);
  /* Generated stars already include the certified spatial inversion.
     Do not impose the old columnwise time-reversal gauge on multiplets. */
  if(opt.symmetry==CRPA_SYMMETRY_COVARIANT)use_tr=0;
  int use_exchange=0,certified=0;
  if(use_tr){
    tr=malloc((size_t)opt.nk*sizeof(*tr));keys=malloc((size_t)opt.nk*sizeof(*keys));
    reps=malloc((size_t)nq*sizeof(*reps));mates=malloc((size_t)nq*sizeof(*mates));
    if(agreed(comm,!tr||!keys||!reps||!mates))use_tr=0;
    if(use_tr&&symmetry_capture(comm,state,opt.nk,dims,tr))use_tr=0;
    if(use_tr){
      for(int k=0;k<opt.nk;k++)if(tr[k]>=0)certified++;
      use_exchange=certified>0&&CRPA_ReciprocalExchange(ewald->table);
      /* q-star reconstruction requires the entire electronic mesh. */
      if(certified!=opt.nk)use_tr=0;
    }
    if(use_tr){
      const int zero[3]={0,0,0};
      for(int k=0;k<opt.nk;k++)keys[k]=-1;
      for(int i=0;i<nq;i++){
        int key=symmetry_index(dims,steps[i]);
        if(keys[key]>=0){use_tr=0;break;}
        keys[key]=i;
      }
      nrep=0;
      for(int i=0;use_tr&&i<nq;i++){
        int key=symmetry_index(dims,steps[i]);
        int j=keys[symmetry_reverse(key,dims,zero)];
        if(j<0||qweight[i]!=qweight[j]){use_tr=0;break;}
        if(i<=j){
          if(rank==root&&CRPA_DielectricReduced(ewald)&&
             dielectric_tr_pair(a,b,q[i],q[j],ewald->cutoff_ry,ewald->dielectric_cutoff_ry)){
            use_tr=0;break;
          }
          reps[nrep]=i;mates[nrep++]=j;
        }
      }
    }
    use_tr=!agreed(comm,!use_tr);
  }
  free(keys);keys=NULL;
  if(!use_tr){free(reps);free(mates);reps=mates=NULL;nrep=nq;}
  if(!use_exchange){free(tr);tr=NULL;}
  int spin_supported=spin_requested&&dims&&steps&&!map&&opt.solver_block>0&&
      ewald->reciprocal&&!ewald->reciprocal_cholesky;
  if(spin_supported){
    double escale=1;
    for(int k=0;k<opt.nk;k++)for(int n=0;n<state[k].nb;n++)escale=fmax(escale,fabs(state[k].E[n]));
    for(int iw=0;iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0){
      /* Near real-axis poles, spectral roundoff may be amplified. */
      if(!(frequency[iw].i>0)||128*DBL_EPSILON*escale>1e-8*frequency[iw].i)spin_supported=0;
    }
  }
  if(spin_supported&&spinor_spatial_create(comm,&opt,state,dims,ao,nao,a,b,ewald,&spatial))
    spin_supported=0;
  if((spin_supported&&spatial.n)||
     (spatial_requested&&!spatial_create(comm,&opt,state,dims,ao,nao,a,b,ewald,&spatial)&&spatial.n)){
    sreps=malloc((size_t)nq*sizeof(*sreps));
    owner=malloc((size_t)nq*sizeof(*owner));operation=malloc((size_t)nq*sizeof(*operation));
    int sn=0;
    if(!agreed(comm,!sreps||!owner||!operation)&&
       !spatial_qplan(comm,root,&spatial,nq,q,qweight,dims,steps,a,b,ewald->cutoff_ry,
                     CRPA_DielectricReduced(ewald)?ewald->dielectric_cutoff_ry:0,
                     use_tr,sreps,owner,operation,&sn)){
      use_spatial=1;nrep=sn;
    }
  }
  if(!use_spatial){free(sreps);free(owner);free(operation);sreps=owner=operation=NULL;}
  if(spin_requested&&!use_spatial&&opt.symmetry!=CRPA_SYMMETRY_AUTO){
    if(rank==root)fprintf(stderr,"CRPA: requested spinor symmetry has no supported closed electronic/CWF subgroup\n");
    free(tr);free(reps);free(mates);spatial_free(&spatial);return 1;
  }
  if(spin_requested&&rank==root){
    printf("[cRPA] Spinor symmetry: %s; accepted nonidentity operations %d\n",use_spatial?"q-star":"auto fallback to full q",use_spatial?spatial.n:0);
    if(!spin_supported)printf("[cRPA] Spinor symmetry fallback: unsupported mesh/kernel/frequency or incomplete electronic closure\n");
  }
  if(ngroups>nrep)ngroups=nrep;
  if(rank==root){
    printf("[cRPA] Response symmetry: %s; q representatives %d/%d, exchange k folding %s\n",
           use_spatial?"spatial":use_tr?"time_reversal_only":"none",nrep,nq,
           use_exchange?"on":"off");
    printf("[cRPA] Certified inversion states %d/%d\n",certified,opt.nk);
    if(spatial_requested)printf("[cRPA] Certified nonidentity spatial rotations %d; q-star %s\n",spatial.n,use_spatial?"on":"fallback");
    fflush(stdout);
  }
  /* Parent root is leader of group zero even for a nonzero root. */
  rr=(int)(((long long)rank-root+nr)%nr);
  /* Sort ranks by shared-memory node, then by root-rotated rank. */
  MPI_Comm node=MPI_COMM_NULL;
  int nodeid=rr,ordered=0,*nodes=malloc((size_t)nr*sizeof(*nodes));
  if(agreed(comm,!nodes)){free(nodes);free(tr);free(reps);free(mates);free(sreps);free(owner);free(operation);spatial_free(&spatial);return 1;}
  if(MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,rr,MPI_INFO_NULL,&node)!=MPI_SUCCESS){free(nodes);free(tr);free(reps);free(mates);free(sreps);free(owner);free(operation);spatial_free(&spatial);return 1;}
  if(MPI_Allreduce(MPI_IN_PLACE,&nodeid,1,MPI_INT,MPI_MIN,node)!=MPI_SUCCESS)bad=1;
  if(MPI_Allgather(&nodeid,1,MPI_INT,nodes,1,MPI_INT,comm)!=MPI_SUCCESS)bad=1;
  MPI_Comm_free(&node);
  if(agreed(comm,bad)){free(nodes);free(tr);free(reps);free(mates);free(sreps);free(owner);free(operation);spatial_free(&spatial);return 1;}
  for(int j=0;j<nr;j++){
    int rj=(int)(((long long)j-root+nr)%nr);
    ordered+=nodes[j]<nodeid||(nodes[j]==nodeid&&rj<rr);
  }
  free(nodes);
  color=(int)((long long)ordered*ngroups/nr);
  if(MPI_Comm_split(comm,color,rr,&group)!=MPI_SUCCESS){free(tr);free(reps);free(mates);free(sreps);free(owner);free(operation);spatial_free(&spatial);return 1;}
  MPI_Comm_rank(group,&gr);MPI_Comm_size(group,&gn);
  if(MPI_Comm_split(comm,gr==0?0:MPI_UNDEFINED,color,&leaders)!=MPI_SUCCESS){
    MPI_Comm_free(&group);free(tr);free(reps);free(mates);free(sreps);free(owner);free(operation);spatial_free(&spatial);return 1;
  }
  if(use_spatial&&opt.symmetry==CRPA_SYMMETRY_COVARIANT&&ngroups>1){
    assignment=spatial_q_assignment(nq,nrep,owner,ngroups,nr);
    if(agreed(comm,!assignment)){free(assignment);assignment=NULL;}
  }
  int nlocal=0;
  for(int job=0;job<nrep;job++)
    if((assignment?assignment[job]:job%ngroups)==color)nlocal++;
  if(rank==root&&use_spatial&&ngroups>1){
    printf("[cRPA] q assignment: %s\n",assignment?"spatial-star weighted":"cyclic");
    fflush(stdout);
  }
  bad=CRPA_BuildPairs(nao,ao,a,b,&np,&pair);
  if(!bad&&opt.solver_block>0)bad=prepare_ao(np,nao,opt.nk,pair,state,nlocal>1,&prep);
  if(dims&&!map)memcpy(prep.dims,dims,sizeof(prep.dims));
  if(use_exchange)prep.tr_k=tr;
  if(spatial.n&&!spinor)prep.spatial=&spatial; /* S1c little groups deferred. */
  if(!map){localmap=malloc((size_t)opt.nk*sizeof(*localmap));if(!localmap)bad=1;}
  if(gr==0){
    qb=malloc(nqout*sizeof(*qb));qs=malloc(nqout*sizeof(*qs));
    if(rank==root){ab=bare;as=screened;}
    else {ab=malloc(nout*sizeof(*ab));as=malloc(nout*sizeof(*as));}
    if(use_spatial){
      star=malloc(n4*sizeof(*star));
      if(!opt.output){stmp=malloc(n4*sizeof(*stmp));sD=malloc(n4*sizeof(*sD));}
    }
    if(!qb||!qs||!ab||!as||(use_spatial&&(!star||(!opt.output&&(!stmp||!sD)))))bad=1;
    else {memset(ab,0,nout*sizeof(*ab));memset(as,0,nout*sizeof(*as));}
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  if(!ewald->reciprocal&&opt.chol_trace_tol>0)cache=CRPA_CacheCreateColumn(gr,gn,np,cache_bytes);
  if(rank==root){printf("[cRPA] q mesh: %d points, %d groups, %d PAO products\n",nrep,ngroups,np);fflush(stdout);}
  if(!ewald->reciprocal&&nlocal>1&&opt.chol_trace_tol==0){
    if(opt.solver_block>0)cache=CRPA_CacheCreateDist(gr,gn,np,opt.solver_block,cache_bytes);
    else cache=CRPA_CacheCreate(gr,gn,np,cache_bytes);
  }
  opt.root=0;opt.response=NULL;
  for(long long job=0;job<nrep;job++){
    if((assignment?assignment[job]:job%ngroups)!=color)continue;
    int iq=use_spatial?sreps[job]:use_tr?reps[job]:(int)job;
    int jq=!use_spatial&&use_tr?mates[job]:iq;
    const int *current=map?map+(size_t)iq*opt.nk:localmap;
    if(!map){
      bad=CRPA_CaptureKQ(dims,steps[iq],localmap);
      if(agreed(group,bad)){bad=1;break;}
    }
    double qstart=MPI_Wtime();
    if(gr==0){printf("[cRPA] group %d q %lld/%d started (%.8g %.8g %.8g)\n",color,job+1,nrep,q[iq][0],q[iq][1],q[iq][2]);fflush(stdout);}
    /* Contract each distinct star arm in the pair projection itself.
       For antiunitary arms use (D* W D^T)^T = D W^T D^H at the same z:
       conjugate the sewing, then swap pair indices, never conjugate W(z)
       on a dynamic frequency list. Retain the static-only path. */
    CRPA_Options qopt=opt;
    if(spinor)qopt.symmetry=CRPA_SYMMETRY_NONE; /* Full-k response at each representative. */
    CRPA_OutputSelection arms={0};
    int slot[97],narm=1,*arm_pairs=NULL,(*arm_entry)[2]=NULL;
    const dcomplex *rot[97]={NULL};dcomplex *anti_rot[97]={NULL};
    int anti_arm[97]={0};
    dcomplex *arm_bare=qb,*arm_screened=qs;
    size_t qcount=n4;
    for(int h=0;h<97;h++)slot[h]=-1;
    slot[0]=0;
    if(use_spatial&&opt.output){
      const CRPA_OutputSelection *base=opt.output;
      for(int j=0;j<nq;j++)if(owner[j]==job){
        int h=operation[j]<0?-operation[j]-1:operation[j];
        if(h<0||h>spatial.n||h>=97){bad=1;break;}
        if(slot[h]<0){
          const CRPA_SpatialOp *op=spatial.op+h-1;
          rot[narm]=op->U;
          if(op->antiunitary){
            size_t ww=(size_t)opt.nw*opt.nw;
            anti_rot[narm]=malloc(ww*sizeof(dcomplex));
            if(!anti_rot[narm]){bad=1;break;}
            for(size_t t=0;t<ww;t++)anti_rot[narm][t]=sconj(op->U[t]);
            rot[narm]=anti_rot[narm];anti_arm[narm]=dynamic_selected;
          }
          slot[h]=narm++;
        }
      }
      if(!bad&&narm>1){
        bad=base->ncol<=0||base->ncol>INT_MAX/narm||base->count>INT_MAX/2/narm||
            n4>SIZE_MAX/(size_t)narm/(size_t)nfreq/sizeof(dcomplex);
        if(!bad){
          arms.count=base->count*narm;arms.ncol=base->ncol*narm;
          arms.rotation_stride=base->ncol;arms.rotations=rot;qcount=(size_t)arms.count;
          if((size_t)arms.ncol>SIZE_MAX/sizeof(*arm_pairs)||
             (size_t)arms.count>SIZE_MAX/sizeof(*arm_entry))bad=1;
        }
        if(!bad){
          arm_pairs=malloc((size_t)arms.ncol*sizeof(*arm_pairs));
          arm_entry=malloc((size_t)arms.count*sizeof(*arm_entry));
          if(gr==0){
            arm_bare=malloc(qcount*nfreq*sizeof(*arm_bare));
            arm_screened=malloc(qcount*nfreq*sizeof(*arm_screened));
          }
          bad=!arm_pairs||!arm_entry||(gr==0&&(!arm_bare||!arm_screened));
        }
        if(!bad){
          for(int h=0;h<narm;h++){
            int shift=h*base->ncol;
            memcpy(arm_pairs+shift,base->pairs,(size_t)base->ncol*sizeof(*arm_pairs));
            for(int j=0;j<base->count;j++)for(int k=0;k<2;k++)
              arm_entry[h*base->count+j][k]=shift+base->entry[j][anti_arm[h]?1-k:k];
          }
          arms.pairs=arm_pairs;arms.entry=(const int (*)[2])arm_entry;qopt.output=&arms;
        }
      }
    }
    bad=agreed(group,bad);
    if(!bad)bad=run_prepared_q(group,qopt,state,current,ao,nao,a,b,
                  q[iq],orbital,ctx,ewald,cutoff,nfreq,frequency,arm_bare,arm_screened,np,pair,cache,&prep);
    if(gr==0&&!bad)for(int ir=0;ir<nR;ir++)for(int iw=0;iw<nfreq;iw++){
      size_t off=(size_t)ir*nqout+(size_t)iw*n4;
      bad|=CRPA_AccumulateOutputR(&opt,qweight[iq],q[iq],R[ir],arm_bare+(size_t)iw*qcount,ab+off);
      bad|=CRPA_AccumulateOutputR(&opt,qweight[iq],q[iq],R[ir],arm_screened+(size_t)iw*qcount,as+off);
    }
    if(gr==0&&!bad&&use_spatial)for(int j=0;j<nq;j++)if(j!=iq&&owner[j]==job){
      int h=operation[j],conjugate=h<0;
      if(conjugate)h=-h-1;
      for(int iw=0;iw<nfreq;iw++)for(int screened_flag=0;screened_flag<2;screened_flag++){
        const dcomplex *src=(screened_flag?arm_screened:arm_bare)+(size_t)iw*qcount;
        if(opt.output)memcpy(star,src+(size_t)slot[h]*n4,n4*sizeof(*star));
        else if(h)CRPA_SpatialTensor(opt.nw,spatial.op[h-1].U,src,star,stmp,sD,spatial.op[h-1].antiunitary);
        else memcpy(star,src,n4*sizeof(*star));
        if(conjugate||(!dynamic_selected&&opt.output&&h&&spatial.op[h-1].antiunitary))
          for(size_t t=0;t<n4;t++)star[t].i=-star[t].i;
        for(int ir=0;ir<nR;ir++){
          size_t off=(size_t)ir*nqout+(size_t)iw*n4;
          bad|=CRPA_AccumulateOutputR(&opt,qweight[j],q[j],R[ir],star,(screened_flag?as:ab)+off);
        }
      }
    }
    if(gr==0&&!bad&&jq!=iq){
      /* All original R values and weights, not a scalar star multiplicity. */
      for(size_t i=0;i<nqout;i++){qb[i].i=-qb[i].i;qs[i].i=-qs[i].i;}
      for(int ir=0;ir<nR;ir++)for(int iw=0;iw<nfreq;iw++){
        size_t off=(size_t)ir*nqout+(size_t)iw*n4;
        bad|=CRPA_AccumulateOutputR(&opt,qweight[jq],q[jq],R[ir],qb+(size_t)iw*n4,ab+off);
        bad|=CRPA_AccumulateOutputR(&opt,qweight[jq],q[jq],R[ir],qs+(size_t)iw*n4,as+off);
      }
    }
    if(arm_bare!=qb)free(arm_bare);
    if(arm_screened!=qs)free(arm_screened);
    for(int h=0;h<97;h++)free(anti_rot[h]);
    free(arm_pairs);free(arm_entry);
    if(agreed(group,bad)){bad=1;break;}
    if(gr==0){printf("[cRPA] group %d q %lld/%d completed %.3f s\n",color,job+1,nrep,MPI_Wtime()-qstart);fflush(stdout);}
  }
  /* Groups may finish at different times; only leaders hold final R arrays. */
  if(agreed(comm,bad)){bad=1;goto done;}
  if(gr==0){
    bad|=reduce_result(leaders,rank==root,ab,bare,nout);
    bad|=reduce_result(leaders,rank==root,as,screened,nout);
  }
  bad=agreed(comm,bad);
done:
  CRPA_CacheFree(cache);free_ao(&prep);free(pair);free(qb);free(qs);free(localmap);free(tr);free(reps);free(mates);
  free(star);free(stmp);free(sD);free(sreps);free(owner);free(operation);free(assignment);spatial_free(&spatial);
  if(gr==0&&rank!=root){free(ab);free(as);}
  if(leaders!=MPI_COMM_NULL)MPI_Comm_free(&leaders);
  MPI_Comm_free(&group);
  return bad;
}


int CRPA_MeshFiniteQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nq,const double (*q)[3],const int *map,const double *qweight,
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened)
{
  return mesh_finite(comm,opt,state,ao,nao,a,b,nq,q,map,qweight,nR,R,ngroups,
       cache_bytes,orbital,ctx,ewald,cutoff,nfreq,frequency,bare,screened,NULL,NULL);
}

/* Uniform tensor mesh, with maps generated only for the currently owned q.
   The state indexing is the same as CRPA_CaptureMeshK/CaptureKQ. */
int CRPA_MeshGridQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int dims[3],const CRPA_AO *ao,int nao,
              const double a[3][3],const double b[3][3],
              int nq,const int (*steps)[3],const double *qweight,
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened)
{
  int nk=1,bad=!dims||!steps||nq<=0;
  double (*q)[3]=NULL;
  if(!bad)for(int l=0;l<3;l++){
    if(dims[l]<=0||nk>INT_MAX/dims[l]){bad=1;break;}
    nk*=dims[l];
  }
  if(nk!=opt.nk||(size_t)nq>SIZE_MAX/sizeof(*q))bad=1;
  if(!bad){q=malloc((size_t)nq*sizeof(*q));bad=!q;}
  if(agreed(comm,bad)){free(q);return 1;}
  for(int iq=0;iq<nq;iq++)for(int l=0;l<3;l++)
    q[iq][l]=(double)steps[iq][l]/dims[l];
  bad=mesh_finite(comm,opt,state,ao,nao,a,b,nq,(const double (*)[3])q,NULL,
       qweight,nR,R,ngroups,cache_bytes,orbital,ctx,ewald,cutoff,nfreq,
       frequency,bare,screened,dims,steps);
  free(q);return bad;
}
