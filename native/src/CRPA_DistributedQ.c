#include "CRPA_Dist_Internal.h"
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>
#include <string.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef CRPA_SCALAPACK
#include <mkl_cblas.h>
#include <mkl_service.h>
#include <mkl_dfti.h>
#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern int Csys2blacs_handle(MPI_Comm);
extern void Cfree_blacs_system_handle(int);
extern void Cblacs_gridinit(int*,char*,int,int);
extern void Cblacs_gridinfo(int,int*,int*,int*,int*);
extern void Cblacs_gridexit(int);
extern void F77_NAME(descinit,DESCINIT)(int*,int*,int*,int*,int*,int*,int*,int*,int*,int*);
extern void F77_NAME(pzheev,PZHEEV)(char*,char*,int*,dcomplex*,int*,int*,int*,double*,dcomplex*,int*,int*,int*,dcomplex*,int*,double*,int*,int*);
extern void F77_NAME(pzgemr2d,PZGEMR2D)(int*,int*,dcomplex*,int*,int*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(zgemm,ZGEMM)(char*,char*,int*,int*,int*,dcomplex*,const dcomplex*,int*,const dcomplex*,int*,dcomplex*,dcomplex*,int*);
extern void F77_NAME(pzgemm,PZGEMM)(char*,char*,int*,int*,int*,dcomplex*,dcomplex*,int*,int*,int*,dcomplex*,int*,int*,int*,dcomplex*,dcomplex*,int*,int*,int*);
extern void F77_NAME(pzherk,PZHERK)(char*,char*,int*,int*,double*,dcomplex*,int*,int*,int*,double*,dcomplex*,int*,int*,int*);
extern void F77_NAME(pzpotrf,PZPOTRF)(char*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(pzpotrs,PZPOTRS)(char*,int*,int*,dcomplex*,int*,int*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(pzgesv,PZGESV)(int*,int*,dcomplex*,int*,int*,int*,int*,dcomplex*,int*,int*,int*,int*);

typedef struct {
  MPI_Comm comm;
  int rank,nr,pr,pc,ir,ic,b,handle,ctxt;
} CRPA_Grid2D;
typedef struct {
  int m,n,mr,mc,ld,d[9];
  size_t stride;
  dcomplex *v;
} CRPA_DMat;

static int agreed(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

static int alloc_mat(CRPA_Grid2D *g,int m,int n,int nt,CRPA_DMat *a)
{
  int zero=0,info=0;
  if(m<=0||n<=0||nt<=0)return 1;
  a->m=m;a->n=n;
  a->mr=CRPA_LocalSize(m,g->b,g->ir,g->pr);
  a->mc=CRPA_LocalSize(n,g->b,g->ic,g->pc);
  a->ld=a->mr?a->mr:1;
  if((size_t)a->ld>SIZE_MAX/(size_t)(a->mc?a->mc:1)/sizeof(dcomplex)/(size_t)nt)return 1;
  a->stride=(size_t)a->ld*(a->mc?a->mc:1);
  F77_NAME(descinit,DESCINIT)(a->d,&m,&n,&g->b,&g->b,&zero,&zero,&g->ctxt,&a->ld,&info);
  if(info)return 1;
  a->v=calloc(a->stride*(size_t)nt,sizeof(*a->v));
  return !a->v;
}

static int row(const CRPA_Grid2D *g,int i){return CRPA_GlobalIndex(i,g->b,g->ir,g->pr);}
static int col(const CRPA_Grid2D *g,int j){return CRPA_GlobalIndex(j,g->b,g->ic,g->pc);}

static void gemm(char ta,char tb,int m,int n,int k,CRPA_DMat *a,CRPA_DMat *b,
                 double beta,CRPA_DMat *c)
{
  int one=1;
  dcomplex alpha={1,0},be={beta,0};
  F77_NAME(pzgemm,PZGEMM)(&ta,&tb,&m,&n,&k,&alpha,
       a->v,&one,&one,a->d,b->v,&one,&one,b->d,&be,c->v,&one,&one,c->d);
}

#define CRPA_K_BATCH 8

static const dcomplex *phases(const CRPA_AOPrepared *prep,const CRPA_State *state,
                             int k,dcomplex *work)
{
  if(prep->ph)return prep->ph+(size_t)k*prep->nr;
  const double *x=state[k].k;
  const double pi2=2*acos(-1.0);
  for(int i=0;i<prep->nr;i++){
    const int *R=prep->R[i];
    double t=pi2*remainder(x[0]*R[0]+x[1]*R[1]+x[2]*R[2],1.0);
    work[i]=(dcomplex){cos(t),sin(t)};
  }
  return work;
}

/* The optional cache contains the same finite lattice sum as phases().
   It is never a plane-wave representation of the electronic states. */
static dcomplex *translation_fft(const CRPA_AOPrepared *p,const CRPA_State *state,
    int nk,int nvisit,const CRPA_DMat *bc,size_t budget)
{
  if(p->dims[0]<=0||p->dims[1]<=0||p->dims[2]<=0||nk<=1||
     (long long)p->dims[0]*p->dims[1]*p->dims[2]!=nk||
     (double)p->first[p->ng]*nvisit<=2.0*p->ng*nk*log2((double)nk))return NULL;
  size_t cap=budget/sizeof(dcomplex);
  int nc=bc->mc?bc->mc:1;
  /* The capture's lexicographic tensor order is required, not merely nk. */
  for(int k=0;k<nk;k++){
    int ix=k/p->dims[2]/p->dims[1],iy=k/p->dims[2]%p->dims[1],iz=k%p->dims[2];
    int id[3]={ix,iy,iz};
    for(int l=0;l<3;l++)
      if(fabs(remainder(state[k].k[l]-state[0].k[l]-(double)id[l]/p->dims[l],1.0))
         >64*DBL_EPSILON)return NULL;
  }
  if((size_t)p->ng>cap/(size_t)nk/(size_t)nc)return NULL;
  size_t total=(size_t)nc*p->ng*nk;
  dcomplex *v=calloc(total,sizeof(*v));
  if(!v)return NULL;
  MKL_LONG dims[3]={p->dims[0],p->dims[1],p->dims[2]};
  DFTI_DESCRIPTOR_HANDLE plan=NULL;
  MKL_LONG err=DftiCreateDescriptor(&plan,DFTI_DOUBLE,DFTI_COMPLEX,3,dims);
  if(!err)err=DftiCommitDescriptor(plan);
  const double pi2=2*acos(-1.0);
  for(int a=0;a<bc->mc&&!err;a++)for(int g=0;g<p->ng&&!err;g++){
    dcomplex *x=v+((size_t)a*p->ng+g)*nk;
    for(int i=p->first[g];i<p->first[g+1];i++){
      const int *R=p->R[p->rid[i]];
      int ix=0;
      for(int j=0;j<3;j++){
        int t=R[j]%p->dims[j];if(t<0)t+=p->dims[j];
        ix=ix*p->dims[j]+t;
      }
      double t=pi2*remainder(state[0].k[0]*R[0]+state[0].k[1]*R[1]+state[0].k[2]*R[2],1.0);
      dcomplex z=bc->v[i+(size_t)a*bc->ld];
      double c=cos(t),s=sin(t);
      x[ix].r+=z.r*c+z.i*s;x[ix].i+=z.r*s-z.i*c;
    }
    err=DftiComputeBackward(plan,x);
  }
  if(plan)DftiFreeDescriptor(&plan);
  if(err){free(v);return NULL;}
  return v;
}

static int zero_transition(const CRPA_Options *o,const CRPA_State *l,
                           const CRPA_State *r,int n,int m)
{
  if(l->collinear&&((n<l->nb/2)!=(m<r->nb/2)))return 1;
  if(o->constrained==1&&l->d[n]==1&&r->d[m]==1)return 1;
  if(o->constrained==2&&(l->d[n]==0||r->d[m]==0))return 1;
  if(l->f[n]!=r->f[m])return 0;
  if(o->kbt==0)return 1;
  return l->df[n]==0&&r->df[m]==0;
}

/* Each group is one k point, with its own compact left/right band count.
   The two batch calls share the same per-alpha AO blocks and scratch. */
static void project_batch(int nk,int nao,int ns,const int *nl,const int *nr,
                  size_t dd,size_t dc,size_t cc,dcomplex *D,dcomplex *tmp,
                  dcomplex *out,const dcomplex *left,const dcomplex *right,
                  const size_t *lo,const size_t *ro)
{
  CBLAS_TRANSPOSE ta[CRPA_K_BATCH],tb[CRPA_K_BATCH];
  MKL_INT m[CRPA_K_BATCH],n[CRPA_K_BATCH],k[CRPA_K_BATCH],
          lda[CRPA_K_BATCH],ldb[CRPA_K_BATCH],ldc[CRPA_K_BATCH],gs[CRPA_K_BATCH];
  dcomplex alpha[CRPA_K_BATCH],beta[CRPA_K_BATCH];
  const void *a[CRPA_K_BATCH],*b[CRPA_K_BATCH];
  void *c[CRPA_K_BATCH];
  /* Use the same spatial Coulomb blocks for both spin components.
     Sum their amplitudes before the transition outer product. */
  for(int s=0;s<ns;s++){
    for(int j=0;j<nk;j++){
      ta[j]=tb[j]=CblasNoTrans;m[j]=k[j]=lda[j]=ldc[j]=nao;
      ldb[j]=ns*nao;n[j]=nr[j];
      gs[j]=1;alpha[j]=(dcomplex){1,0};beta[j]=(dcomplex){0,0};
      a[j]=D+(size_t)j*dd;b[j]=right+ro[j]+s*nao;c[j]=tmp+(size_t)j*dc;
    }
    cblas_zgemm_batch(CblasColMajor,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc,nk,gs);
    for(int j=0;j<nk;j++){
      ta[j]=CblasConjTrans;m[j]=ldc[j]=nl[j];
      lda[j]=ns*nao;ldb[j]=nao;beta[j]=(dcomplex){s?1:0,0};
      a[j]=left+lo[j]+s*nao;b[j]=tmp+(size_t)j*dc;c[j]=out+(size_t)j*cc;
    }
    cblas_zgemm_batch(CblasColMajor,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc,nk,gs);
  }
}
static dcomplex vertex(dcomplex l,dcomplex r,dcomplex p)
{
  double x=l.r*r.r+l.i*r.i,y=l.r*r.i-l.i*r.r;
  dcomplex z={x*p.r-y*p.i,x*p.i+y*p.r};return z;
}

/* v = B B^H, L = B^H. Keep precisely the eigenvalue modes of the
   existing dense factorization, without a root copy of v or eigenvectors. */
static int factor(CRPA_Grid2D *g,CRPA_DMat *v,double cutoff,CRPA_DMat *B,int *na)
{
  CRPA_DMat Z={0};
  double *eval=NULL,*rw=NULL,rquery=0;
  dcomplex *work=NULL,query={0,0};
  int n=v->m,info=0,one=1,lwork=-1,lrwork=-1,first,bad=0;
  char job='V',upper='U';
  bad=alloc_mat(g,n,n,1,&Z);
  eval=malloc((size_t)n*sizeof(*eval));bad|=!eval;
  if(agreed(g->comm,bad)){bad=1;goto done;}
  F77_NAME(pzheev,PZHEEV)(&job,&upper,&n,v->v,&one,&one,v->d,eval,
       Z.v,&one,&one,Z.d,&query,&lwork,&rquery,&lrwork,&info);
  bad=info||!isfinite(query.r)||!isfinite(rquery)||query.r<1||rquery<1||
      query.r>INT_MAX||rquery>INT_MAX;
  if(!bad){
    lwork=(int)ceil(query.r);lrwork=(int)ceil(rquery);
    if((size_t)lwork>SIZE_MAX/sizeof(*work)||(size_t)lrwork>SIZE_MAX/sizeof(*rw))bad=1;
    else {work=malloc((size_t)lwork*sizeof(*work));rw=malloc((size_t)lrwork*sizeof(*rw));bad=!work||!rw;}
  }
  if(agreed(g->comm,bad)){bad=1;goto done;}
  F77_NAME(pzheev,PZHEEV)(&job,&upper,&n,v->v,&one,&one,v->d,eval,
       Z.v,&one,&one,Z.d,work,&lwork,rw,&lrwork,&info);
  if(agreed(g->comm,info!=0)){bad=1;goto done;}
  /* Eigenvalues are replicated by PZHEEV. Use one common cutoff decision. */
  if(MPI_Bcast(eval,n,MPI_DOUBLE,0,g->comm)!=MPI_SUCCESS)bad=1;
  for(int i=0;i<n;i++)if(!isfinite(eval[i]))bad=1;
  if(eval[n-1]<=0||eval[0]<-1e-10*eval[n-1])bad=1;
  for(first=0;first<n;first++)if(eval[first]>cutoff&&eval[first]>0)break;
  *na=n-first;if(*na<=0)bad=1;
  if(agreed(g->comm,bad)){bad=1;goto done;}
  /* Release v and solver work before the rectangular factor allocation. */
  free(v->v);v->v=NULL;free(work);work=NULL;free(rw);rw=NULL;
  bad=alloc_mat(g,n,*na,1,B);
  if(agreed(g->comm,bad)){bad=1;goto done;}
  int from=first+1;
  F77_NAME(pzgemr2d,PZGEMR2D)(&n,na,Z.v,&one,&from,Z.d,B->v,&one,&one,B->d,&g->ctxt);
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int j=0;j<B->mc;j++){
    double s=sqrt(eval[first+col(g,j)]);
    for(int i=0;i<B->mr;i++){
      dcomplex *z=B->v+i+(size_t)j*B->ld;
      z->r*=s;z->i*=s;
      if(!isfinite(z->r)||!isfinite(z->i))bad=1;
    }
  }
  bad=agreed(g->comm,bad);
done:
  free(Z.v);free(eval);free(work);free(rw);
  return bad;
}

extern void F77_NAME(zgemv,ZGEMV)(char*,int*,int*,dcomplex*,const dcomplex*,int*,
                                      const dcomplex*,int*,dcomplex*,dcomplex*,int*);

/* A 1D cyclic-row factor is grown only as pivots are accepted. Transfer
   the finished rectangular B to the existing 2D process grid once.
   No np x np Coulomb allocation, and no fixed maximum rank cutoff. */
static int factor_pivoted(CRPA_Grid2D *g,CRPA_Options *opt,const CRPA_Pair *pair,
              const CRPA_AO *ao,const double a[3][3],const double b[3][3],
              const double q[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,CRPA_DMat *B,CRPA_CoulombCache *cache)
{
  CRPA_ColumnContext *c=NULL;
  int n=opt->np,m=CRPA_LocalSize(n,1,g->rank,g->nr),ld=m?m:1;
  int na=0,cap=0,bad=0,ctxt1=-1,info=0,one=1,zero=0,desc[9],pr,pc,ir,ic;
  double tol=opt->chol_trace_tol,scale=0,trace=0,neg_tol=0;
  double *d=NULL;
  unsigned char *picked=NULL;
  dcomplex *local=NULL,*column=NULL,*pivotrow=NULL;
  dcomplex *rx=NULL,*rp=NULL;
  int ng=0,*rrows=NULL;
  CRPA_ReciprocalG *rgvec=NULL;
  struct {double value;int index;} in,out;
  bad=!isfinite(tol)||tol<=0;
  if(g->rank==opt->root){printf("[cRPA] Coulomb samples and form factors started\n");fflush(stdout);}
  if(!bad&&ewald->reciprocal){
    bad=CRPA_ReciprocalList(a,b,q,ewald->cutoff_ry,&ng,&rgvec);
    if(!bad&&(ng>INT_MAX/2||(size_t)ld>SIZE_MAX/(size_t)ng/sizeof(*rx)))bad=1;
    if(!bad){
      rx=malloc((size_t)ld*ng*sizeof(*rx));rp=malloc((size_t)ng*sizeof(*rp));
      rrows=malloc((size_t)ld*sizeof(*rrows));bad=!rx||!rp||!rrows;
    }
    if(!bad){
      for(int i=0;i<m;i++)rrows[i]=CRPA_GlobalIndex(i,1,g->rank,g->nr);
      bad=CRPA_ReciprocalFill(ewald->table,n,m,rrows,ng,rgvec,ld,rx);
    }
  }else if(!bad)bad=CRPA_ColumnOpenCached(n,pair,ao,a,b,q,orbital,ctx,ewald,g->rank,g->nr,&c,cache);
  if((size_t)ld>SIZE_MAX/sizeof(*column))bad=1;
  if(!bad){
    d=malloc((size_t)ld*sizeof(*d));picked=calloc((size_t)ld,sizeof(*picked));
    column=malloc((size_t)ld*sizeof(*column));
    bad=!d||!picked||!column;
  }
  if(agreed(g->comm,bad)){bad=1;goto done;}
  if(g->rank==opt->root){printf("[cRPA] Coulomb diagonal started\n");fflush(stdout);}
  if(ewald->reciprocal){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<m;i++){
      double x=0;for(int j=0;j<ng;j++){dcomplex z=rx[i+(size_t)j*ld];x+=z.r*z.r+z.i*z.i;}
      column[i]=(dcomplex){x,0};
    }
  }else bad=CRPA_ColumnEvaluate(c,-1,column);
  if(agreed(g->comm,bad)){bad=1;goto done;}
  for(int i=0;i<m;i++){
    d[i]=column[i].r;
    if(!isfinite(d[i]))bad=1;
    scale=fmax(scale,d[i]);
  }
  if(MPI_Allreduce(MPI_IN_PLACE,&scale,1,MPI_DOUBLE,MPI_MAX,g->comm)!=MPI_SUCCESS)bad=1;
  if(!isfinite(scale)||scale<=0)bad=1;
  neg_tol=1e-10*scale;
  for(int i=0;i<m;i++){
    if(d[i]<-neg_tol)bad=1;
    else if(d[i]<0)d[i]=0;
  }
  if(agreed(g->comm,bad)){bad=1;goto done;}
  if(g->rank==opt->root){printf("[cRPA] Coulomb diagonal completed; pivoting\n");fflush(stdout);}
  while(1){
    trace=0;in.value=-1;in.index=INT_MAX;
    for(int i=0;i<m;i++)if(!picked[i]){
      int ip=CRPA_GlobalIndex(i,1,g->rank,g->nr);
      trace+=d[i];
      if(d[i]>in.value||(d[i]==in.value&&ip<in.index)){
        in.value=d[i];in.index=ip;
      }
    }
    if(MPI_Allreduce(MPI_IN_PLACE,&trace,1,MPI_DOUBLE,MPI_SUM,g->comm)!=MPI_SUCCESS)bad=1;
    if(!isfinite(trace)||trace<0)bad=1;
    if(agreed(g->comm,bad)){bad=1;goto done;}
    /* For a PSD residual, ||v-BB^H||_2 <= trace(v-BB^H).
       The requested trace bound is independent of the eigenvalue cutoff. */
    if(g->rank==opt->root&&(na==0||na%100==0)){printf("[cRPA] Cholesky pivots %d trace %.9g Ha\n",na,trace);fflush(stdout);}
    if(trace<=tol)break;
    if(na>=n){bad=1;goto done;}
    if(MPI_Allreduce(&in,&out,1,MPI_DOUBLE_INT,MPI_MAXLOC,g->comm)!=MPI_SUCCESS)bad=1;
    if(out.index<0||out.index>=n||!isfinite(out.value)||out.value<=0)bad=1;
    if(agreed(g->comm,bad)){bad=1;goto done;}
    int pivot=out.index,owner=pivot%g->nr;
    double denom=sqrt(out.value);
    if(na==cap){
      /* Grow geometrically, with a small first allocation. */
      int nc=cap?(cap>n/2?n:cap*2):(n<8?n:8);
      if((size_t)ld>SIZE_MAX/(size_t)nc/sizeof(*local)||
         (size_t)nc>SIZE_MAX/sizeof(*pivotrow))bad=1;
      else{
        dcomplex *tmp=realloc(local,(size_t)ld*nc*sizeof(*tmp));
        if(!tmp)bad=1;else local=tmp;
        tmp=realloc(pivotrow,(size_t)nc*sizeof(*tmp));
        if(!tmp)bad=1;else pivotrow=tmp;
      }
      if(agreed(g->comm,bad)){bad=1;goto done;}
      cap=nc;
    }
    if(ewald->reciprocal){
      if(g->rank==owner)for(int j=0;j<ng;j++){
        dcomplex z=rx[pivot/g->nr+(size_t)j*ld];rp[j]=(dcomplex){z.r,-z.i};
      }
      bad=MPI_Bcast(rp,2*ng,MPI_DOUBLE,owner,g->comm)!=MPI_SUCCESS;
      if(!bad&&m){char N='N';dcomplex plus={1,0},zeroz={0,0};
        F77_NAME(zgemv,ZGEMV)(&N,&m,&ng,&plus,rx,&ld,rp,&one,&zeroz,column,&one);}
    }else bad=CRPA_ColumnEvaluate(c,pivot,column);
    if(agreed(g->comm,bad)){bad=1;goto done;}
    if(na){
      if(g->rank==owner)for(int j=0;j<na;j++){
        dcomplex z=local[pivot/g->nr+(size_t)j*ld];
        pivotrow[j].r=z.r;pivotrow[j].i=-z.i;
      }
      /* Broadcast the conjugate pivot row in bounded MPI counts. */
      for(size_t off=0;off<(size_t)na;){
        size_t count=(size_t)na-off;if(count>INT_MAX/2)count=INT_MAX/2;
        if(MPI_Bcast(pivotrow+off,(int)(2*count),MPI_DOUBLE,owner,g->comm)!=MPI_SUCCESS)bad=1;
        off+=count;
      }
      if(agreed(g->comm,bad)){bad=1;goto done;}
      if(m){
        char tr='N';dcomplex minus={-1,0},plus={1,0};
        F77_NAME(zgemv,ZGEMV)(&tr,&m,&na,&minus,local,&ld,pivotrow,&one,&plus,column,&one);
      }
    }
    /* The pivot diagonal is known from the residual update. Enforce the
       triangular pivot structure; check sampled negative residuals. */
    #pragma omp parallel for reduction(|:bad) schedule(static)
    for(int i=0;i<m;i++){
      int ip=CRPA_GlobalIndex(i,1,g->rank,g->nr);
      dcomplex z=column[i];
      if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      if(picked[i])z.r=z.i=0;
      else if(ip==pivot){
        /* A recomputed nonpositive pivot indicates breakdown. */
        if(z.r<=0)bad=1;
        z.r=denom;z.i=0;picked[i]=1;d[i]=0;
      }
      else{
        z.r/=denom;z.i/=denom;
        d[i]-=z.r*z.r+z.i*z.i;
        if(!isfinite(d[i])||d[i]<-neg_tol)bad=1;
        else if(d[i]<0)d[i]=0;
      }
      if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      local[i+(size_t)na*ld]=z;
    }
    if(!m)local[(size_t)na*ld]=(dcomplex){0,0};
    if(agreed(g->comm,bad)){bad=1;goto done;}
    na++;
  }
  if(na<=0){bad=1;goto done;}
  if(!cache)CRPA_ColumnClose(c);c=NULL;
  free(rx);rx=NULL;free(rp);rp=NULL;free(rrows);rrows=NULL;free(rgvec);rgvec=NULL;
  free(column);column=NULL;free(d);d=NULL;free(picked);picked=NULL;
  free(pivotrow);pivotrow=NULL;
  /* All group ranks belong to both BLACS grids. The destination
     context spans their union for PZGEMR2D. */
  ctxt1=g->handle;
  Cblacs_gridinit(&ctxt1,"Row",g->nr,1);
  Cblacs_gridinfo(ctxt1,&pr,&pc,&ir,&ic);
  bad=pr!=g->nr||pc!=1||ir!=g->rank||ic!=0;
  if(agreed(g->comm,bad)){bad=1;goto done;}
  F77_NAME(descinit,DESCINIT)(desc,&n,&na,&one,&g->b,&zero,&zero,&ctxt1,&ld,&info);
  bad=info!=0;
  if(!bad)bad=alloc_mat(g,n,na,1,B);
  if(agreed(g->comm,bad)){bad=1;goto done;}
  F77_NAME(pzgemr2d,PZGEMR2D)(&n,&na,local,&one,&one,desc,B->v,&one,&one,B->d,&g->ctxt);
  opt->na=na;
  if(g->rank==opt->root)
    printf("CRPA pivoted Cholesky q=(%.12g %.12g %.12g) rank=%d/%d residual_trace=%.12g Ha tolerance=%.12g Ha\n",
           q[0],q[1],q[2],na,n,trace,tol);
done:
  if(!cache)CRPA_ColumnClose(c);free(rx);free(rp);free(rrows);free(rgvec);free(d);free(picked);free(local);free(column);free(pivotrow);
  if(ctxt1>=0)Cblacs_gridexit(ctxt1);
  return bad;
}

/* Gather only the target tensor, in bounded chunks even for large nw.
   No full RHS or full target scratch matrix on non-root ranks. */
#define CRPA_OUTPUT_TILE 65536
static int gather(CRPA_Grid2D *g,CRPA_DMat *a,int root,dcomplex *out,dcomplex *buf)
{
  size_t n=(size_t)a->m*a->n;
  int bad=0;
  for(size_t off=0;off<n;){
    size_t count=n-off;if(count>CRPA_OUTPUT_TILE)count=CRPA_OUTPUT_TILE;
    #pragma omp parallel for reduction(|:bad) schedule(static)
    for(size_t t=0;t<count;t++){
      size_t ix=off+t;
      int i=(int)(ix%a->m),j=(int)(ix/a->m);
      dcomplex z={0,0};
      if((i/g->b)%g->pr==g->ir&&(j/g->b)%g->pc==g->ic){
        int li=(i/g->b/g->pr)*g->b+i%g->b;
        int lj=(j/g->b/g->pc)*g->b+j%g->b;
        z=a->v[li+(size_t)lj*a->ld];
        if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      }
      buf[t]=z;
    }
    if(MPI_Reduce(buf,g->rank==root?out+off:NULL,(int)(2*count),
                  MPI_DOUBLE,MPI_SUM,root,g->comm)!=MPI_SUCCESS)bad=1;
    off+=count;
  }
  return agreed(g->comm,bad);
}

typedef struct {
  int n,nrep,na;
  int *mult,*map;
  dcomplex *phase;
  int product[8][8]; /* Rotation product table for small closed groups. */
} CRPA_Little;
static void little_free(CRPA_Little *l)
{
  free(l->mult);free(l->map);free(l->phase);memset(l,0,sizeof(*l));
}
static int little_product(const CRPA_Spatial *sp,int i,int j)
{
  if(!i)return j;if(!j)return i;
  int q[3][3],identity=1;
  for(int a=0;a<3;a++)for(int b=0;b<3;b++){
    long long x=0;
    for(int c=0;c<3;c++)x+=(long long)sp->op[i-1].Q[a][c]*sp->op[j-1].Q[c][b];
    if(x<INT_MIN||x>INT_MAX)return -1;
    q[a][b]=(int)x;if(x!=(a==b))identity=0;
  }
  if(identity)return 0;
  for(int h=0;h<sp->n;h++)if(!memcmp(q,sp->op[h].Q,sizeof(q)))return h+1;
  return -1;
}
/* Choose a closed rotation subgroup of the certified little group.
   Translations affect the density phases, not the momentum orbit. */
static int little_make(const CRPA_Spatial *sp,const double q[3],
    int na,const CRPA_ReciprocalG *gv,CRPA_Little *l)
{
  if(!sp||!sp->n)return 0;
  int n=sp->n+1,bad=0;
  int *valid=calloc((size_t)n,sizeof(*valid)),*sel=calloc((size_t)n,sizeof(*sel)),
      *trial=malloc((size_t)n*sizeof(*trial)),*scratch=malloc((size_t)na*sizeof(*scratch)),
      *seen=calloc((size_t)sp->nk,sizeof(*seen));
  if(!valid||!sel||!trial||!scratch||!seen){bad=1;goto done;}
  valid[0]=sel[0]=1;
  for(int h=1;h<n;h++)valid[h]=!CRPA_GMap(sp->op+h-1,q,q,na,gv,na,gv,scratch);
  for(int h=1;h<n;h++)if(valid[h]&&!sel[h]){
    memcpy(trial,sel,(size_t)n*sizeof(*trial));trial[h]=1;
    int changed=1,fail=0;
    while(changed&&!fail){
      changed=0;
      for(int i=0;i<n&&!fail;i++)if(trial[i])for(int j=0;j<n;j++)if(trial[j]){
        int k=little_product(sp,i,j);
        if(k<0||!valid[k]){fail=1;break;}
        if(!trial[k]){trial[k]=1;changed=1;}
      }
    }
    if(!fail)memcpy(sel,trial,(size_t)n*sizeof(*sel));
  }
  for(int h=0;h<n;h++)l->n+=sel[h];
  if(l->n<=1){l->n=0;goto done;}
  l->na=na;
  if(l->n<=8){
    int ops[8],count=0;
    for(int h=0;h<n;h++)if(sel[h])ops[count++]=h;
    for(int i=0;i<count;i++)for(int j=0;j<count;j++){
      int p=little_product(sp,ops[i],ops[j]),k=0;
      while(k<count&&ops[k]!=p)k++;
      l->product[i][j]=k<count?k:-1;
    }
  }
  if((size_t)na>SIZE_MAX/(size_t)l->n/sizeof(dcomplex)){bad=1;goto done;}
  l->map=malloc((size_t)l->n*na*sizeof(*l->map));
  l->phase=malloc((size_t)l->n*na*sizeof(*l->phase));
  l->mult=calloc((size_t)sp->nk,sizeof(*l->mult));
  if(!l->map||!l->phase||!l->mult){bad=1;goto done;}
  for(int h=0,idx=0;h<n;h++)if(sel[h]){
    int *map=l->map+(size_t)idx*na;
    dcomplex *ph=l->phase+(size_t)idx*na;
    if(!h)for(int i=0;i<na;i++){map[i]=i;ph[i]=(dcomplex){1,0};}
    else{
      const CRPA_SpatialOp *op=sp->op+h-1;
      if(CRPA_GMap(op,q,q,na,gv,na,gv,map)){bad=1;goto done;}
      for(int i=0;i<na;i++){
        double x=0;for(int j=0;j<3;j++)x-=gv[map[i]].K[j]*op->t[j];
        ph[i]=(dcomplex){cos(x),sin(x)};
      }
    }
    idx++;
  }
  for(int k=0;k<sp->nk;k++)if(!seen[k]){
    int count=0;
    for(int h=0;h<n;h++)if(sel[h]){
      int j=h?sp->op[h-1].kmap[k]:k;
      if(j<0||j>=sp->nk){bad=1;goto done;}
      if(!seen[j]){seen[j]=k+1;count++;}
      else if(seen[j]!=k+1){bad=1;goto done;}
    }
    l->mult[k]=count;l->nrep++;
  }
done:
  free(valid);free(sel);free(trial);free(scratch);free(seen);
  if(bad)little_free(l);return bad;
}
typedef struct {int i,j;dcomplex v;} CRPA_SymEntry;
typedef struct {
  int n,*count,*recvcount,*offset,*recvoffset,*cursor;
  CRPA_SymEntry *send,*recv;
  dcomplex *sum;
} CRPA_SymWork;
static void symwork_free(CRPA_SymWork *w)
{
  free(w->count);free(w->recvcount);free(w->offset);free(w->recvoffset);
  free(w->cursor);free(w->send);free(w->recv);free(w->sum);
  memset(w,0,sizeof(*w));
}
static int symwork_make(const CRPA_Grid2D *g,const CRPA_DMat *P,CRPA_SymWork *w)
{
  size_t n=0;
  for(int j=0;j<P->mc;j++)for(int i=0;i<P->mr;i++)if(row(g,i)>=col(g,j))n++;
  if(n>INT_MAX/sizeof(CRPA_SymEntry))return 1;
  w->n=(int)n;
  w->count=malloc((size_t)g->nr*sizeof(int));w->recvcount=malloc((size_t)g->nr*sizeof(int));
  w->offset=malloc((size_t)g->nr*sizeof(int));w->recvoffset=malloc((size_t)g->nr*sizeof(int));
  w->cursor=malloc((size_t)g->nr*sizeof(int));
  w->send=malloc((n?n:1)*sizeof(*w->send));w->recv=malloc((n?n:1)*sizeof(*w->recv));
  w->sum=malloc(P->stride*sizeof(*w->sum));
  return !w->count||!w->recvcount||!w->offset||!w->recvoffset||!w->cursor||
         !w->send||!w->recv||!w->sum;
}
static int sym_owner(const CRPA_Grid2D *g,int i,int j)
{return ((i/g->b)%g->pr)*g->pc+(j/g->b)%g->pc;}
static int sym_local(int i,int b,int np){return (i/b/np)*b+i%b;}
static dcomplex sym_mul(dcomplex x,dcomplex y)
{return (dcomplex){x.r*y.r-x.i*y.i,x.r*y.i+x.i*y.r};}
/* P_full = |H|^-1 sum_g T_g P_orbit T_g^H. Exchange only owned lower
   triangle entries; do not replicate a dense response on every rank. */
static int little_average(const CRPA_Grid2D *g,CRPA_DMat *P,
    const CRPA_Little *l,CRPA_SymWork *w)
{
  const int nr=g->nr,bytes=(int)sizeof(CRPA_SymEntry);
  double inv=1.0/l->n;
  for(size_t i=0;i<P->stride;i++)w->sum[i]=(dcomplex){P->v[i].r*inv,P->v[i].i*inv};
  for(int h=1;h<l->n;h++){
    const int *map=l->map+(size_t)h*l->na;
    const dcomplex *ph=l->phase+(size_t)h*l->na;
    memset(w->count,0,(size_t)nr*sizeof(int));
    for(int j=0;j<P->mc;j++)for(int i=0;i<P->mr;i++){
      int a=row(g,i),b=col(g,j);if(a<b)continue;
      int x=map[a],y=map[b];if(x<y){int z=x;x=y;y=z;}
      w->count[sym_owner(g,x,y)]++;
    }
    if(MPI_Alltoall(w->count,1,MPI_INT,w->recvcount,1,MPI_INT,g->comm)!=MPI_SUCCESS)return 1;
    int ns=0,nt=0,bad=0;
    for(int r=0;r<nr;r++){
      if(w->count[r]<0||w->recvcount[r]<0||w->count[r]>w->n-ns||w->recvcount[r]>w->n-nt){bad=1;break;}
      w->offset[r]=w->cursor[r]=ns;w->recvoffset[r]=nt;
      ns+=w->count[r];nt+=w->recvcount[r];
    }
    if(agreed(g->comm,bad||ns!=w->n||nt!=w->n))return 1;
    for(int j=0;j<P->mc;j++)for(int i=0;i<P->mr;i++){
      int a=row(g,i),b=col(g,j);if(a<b)continue;
      int x=map[a],y=map[b];
      dcomplex phase=sym_mul(ph[a],(dcomplex){ph[b].r,-ph[b].i});
      dcomplex v=sym_mul(phase,P->v[i+(size_t)j*P->ld]);
      if(x<y){int z=x;x=y;y=z;v.i=-v.i;}
      int dest=sym_owner(g,x,y);
      w->send[w->cursor[dest]++]=(CRPA_SymEntry){x,y,v};
    }
    for(int r=0;r<nr;r++){
      w->count[r]*=bytes;w->recvcount[r]*=bytes;w->offset[r]*=bytes;w->recvoffset[r]*=bytes;
    }
    if(MPI_Alltoallv(w->send,w->count,w->offset,MPI_BYTE,
          w->recv,w->recvcount,w->recvoffset,MPI_BYTE,g->comm)!=MPI_SUCCESS)return 1;
    for(int i=0;i<nt;i++){
      const CRPA_SymEntry *e=w->recv+i;
      int x=sym_local(e->i,g->b,g->pr),y=sym_local(e->j,g->b,g->pc);
      if(e->i<e->j||sym_owner(g,e->i,e->j)!=g->rank||x>=P->mr||y>=P->mc){bad=1;continue;}
      dcomplex *z=w->sum+x+(size_t)y*P->ld;z->r+=inv*e->v.r;z->i+=inv*e->v.i;
    }
    if(agreed(g->comm,bad))return 1;
  }
  memcpy(P->v,w->sum,P->stride*sizeof(*P->v));
  return 0;
}

/* Diagonalize a two-operation little group using its monomial unitary.
   A scalar projective phase does not affect conjugation of the response. */
typedef struct {int i,j;double a;dcomplex b;} CRPA_ParityColumn;
static int parity_make(const CRPA_Little *l,CRPA_ParityColumn *u,int *split)
{
  if(!l||l->n!=2||l->na<=0)return 1;
  int n=l->na;const int *map=l->map+n;const dcomplex *ph=l->phase+n;
  for(int i=0;i<n;i++)if(map[i]<0||map[i]>=n||map[map[i]]!=i)return 1;
  dcomplex sq=sym_mul(ph[0],ph[map[0]]);
  double t=-0.5*atan2(sq.i,sq.r);
  dcomplex z={cos(t),sin(t)};
  int count=0;
  for(int sign=1;sign>=-1;sign-=2){
    for(int i=0;i<n;i++){
      int j=map[i];if(j<i)continue;
      dcomplex a=sym_mul(z,ph[i]),b=sym_mul(z,ph[j]);
      dcomplex c=sym_mul(a,b);
      if(hypot(c.r-1,c.i)>512*DBL_EPSILON||
         fabs(hypot(a.r,a.i)-1)>512*DBL_EPSILON)return 1;
      if(i==j){
        if(hypot(a.r-sign,a.i)<=512*DBL_EPSILON){
          if(count>=n)return 1;
          u[count++]=(CRPA_ParityColumn){i,i,1,{0,0}};
        }
      }else{
        double v=1/sqrt(2.0);
        if(count>=n)return 1;
        u[count++]=(CRPA_ParityColumn){i,j,v,{sign*v*a.r,sign*v*a.i}};
      }
    }
    if(sign==1)*split=count;
  }
  return count!=n||*split<=0||*split>=n;
}
static int parity_fill_legacy(const CRPA_Grid2D *g,CRPA_DMat *B,
    const CRPA_ReciprocalTable *table,int np,const int *rows,
    const CRPA_ReciprocalG *gv,CRPA_ReciprocalG *localg,
    const CRPA_ParityColumn *u)
{
  /* Fill B U directly in bounded column tiles; no global matrix copy. */
  const int tile=16;
  if(!B->mc||!B->mr)return 0;
  if((size_t)B->ld>SIZE_MAX/(size_t)tile/sizeof(dcomplex))return 1;
  dcomplex *tmp=malloc((size_t)B->ld*tile*sizeof(*tmp));
  if(!tmp)return 1;
  for(int j=0;j<B->mc;j++)localg[j]=gv[u[col(g,j)].i];
  int bad=CRPA_ReciprocalFill(table,np,B->mr,rows,B->mc,localg,B->ld,B->v);
  for(int j=0;j<B->mc&&!bad;j+=tile){
    int n=B->mc-j;if(n>tile)n=tile;
    for(int t=0;t<n;t++)localg[t]=gv[u[col(g,j+t)].j];
    bad=CRPA_ReciprocalFill(table,np,B->mr,rows,n,localg,B->ld,tmp);
    if(bad)break;
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t++){
      CRPA_ParityColumn c=u[col(g,j+t)];
      for(int i=0;i<B->mr;i++){
        dcomplex *x=B->v+i+(size_t)(j+t)*B->ld;
        dcomplex y=sym_mul(tmp[i+(size_t)t*B->ld],c.b);
        x->r=c.a*x->r+y.r;x->i=c.a*x->i+y.i;
      }
    }
  }
  free(tmp);return bad;
}

/* A full elementary-abelian little group admits character projectors.
   Do not discard cross blocks for a proper subgroup of a nonabelian group. */
#define CRPA_GRAM_MAX_BLOCKS 8
typedef struct {int n,end[CRPA_GRAM_MAX_BLOCKS],partner[CRPA_GRAM_MAX_BLOCKS];} CRPA_GramBlocks;
typedef struct {
  int n,index[CRPA_GRAM_MAX_BLOCKS];
  dcomplex coefficient[CRPA_GRAM_MAX_BLOCKS];
} CRPA_CharacterColumn;

static int character_make(const CRPA_Little *l,CRPA_CharacterColumn *u,
                          CRPA_GramBlocks *blocks)
{
  int ng=l->n,na=l->na,dim=1,count=0,bad=1;
  int ops[CRPA_GRAM_MAX_BLOCKS]={0},used[CRPA_GRAM_MAX_BLOCKS]={1};
  int *maps=NULL,*seen=NULL;
  dcomplex *phases=NULL;
  const double eps=512*DBL_EPSILON;
  if((ng!=4&&ng!=8)||na<=0)return 1;
  if((size_t)na>SIZE_MAX/(size_t)ng/sizeof(dcomplex))return 1;
  for(int h=0;h<ng;h++){
    if(l->product[h][h]!=0)return 1;
    for(int j=0;j<ng;j++)
      if(l->product[h][j]<0||l->product[h][j]>=ng||
         l->product[h][j]!=l->product[j][h])return 1;
  }
  maps=malloc((size_t)ng*na*sizeof(*maps));
  phases=malloc((size_t)ng*na*sizeof(*phases));
  seen=malloc((size_t)na*sizeof(*seen));
  if(!maps||!phases||!seen)goto done;
  for(int i=0;i<na;i++){maps[i]=i;phases[i]=(dcomplex){1,0};}
  for(int h=1;h<ng;h++)if(!used[h]){
    const int *m=l->map+(size_t)h*na;
    const dcomplex *p=l->phase+(size_t)h*na;
    if(dim>ng/2)goto done;
    for(int i=0;i<na;i++)if(m[i]<0||m[i]>=na||m[m[i]]!=i)goto done;
    dcomplex sq=sym_mul(p[0],p[m[0]]);
    double theta=-0.5*atan2(sq.i,sq.r);
    dcomplex z={cos(theta),sin(theta)};
    for(int i=0;i<na;i++){
      dcomplex v=sym_mul(z,p[i]),w=sym_mul(z,p[m[i]]);
      dcomplex t=sym_mul(v,w);
      if(hypot(t.r-1,t.i)>eps||fabs(hypot(v.r,v.i)-1)>eps)goto done;
    }
    for(int j=0;j<dim;j++){
      int hnew=l->product[h][ops[j]];
      if(hnew<0||hnew>=ng||used[hnew])goto done;
      ops[dim+j]=hnew;used[hnew]=1;
      const int *old=maps+(size_t)j*na;
      const dcomplex *oldp=phases+(size_t)j*na;
      int *dest=maps+(size_t)(dim+j)*na;
      dcomplex *destp=phases+(size_t)(dim+j)*na;
      const int *actual=l->map+(size_t)hnew*na;
      const dcomplex *actualp=l->phase+(size_t)hnew*na;
      dcomplex scalar={0,0};
      for(int i=0;i<na;i++){
        dest[i]=m[old[i]];
        destp[i]=sym_mul(sym_mul(z,p[old[i]]),oldp[i]);
        dcomplex reverse=sym_mul(oldp[m[i]],sym_mul(z,p[i]));
        if(dest[i]!=old[m[i]]||dest[i]!=actual[i]||
           hypot(destp[i].r-reverse.r,destp[i].i-reverse.i)>eps)goto done;
        dcomplex ratio=sym_mul(actualp[i],(dcomplex){destp[i].r,-destp[i].i});
        if(!i)scalar=ratio;
        if(fabs(hypot(ratio.r,ratio.i)-1)>eps||
           hypot(ratio.r-scalar.r,ratio.i-scalar.i)>eps)goto done;
      }
    }
    dim*=2;
  }
  if(dim!=ng)goto done;
  blocks->n=0;
  for(int ch=0;ch<ng;ch++){
    int before=count;
    memset(seen,0,(size_t)na*sizeof(*seen));
    for(int i=0;i<na;i++)if(!seen[i]){
      CRPA_CharacterColumn c={0};
      for(int h=0;h<ng;h++){
        int ix=maps[(size_t)h*na+i],k=0,sgn=1;
        while(k<c.n&&c.index[k]!=ix)k++;
        if(k==c.n){
          if(c.n>=ng)goto done;
          c.index[c.n++]=ix;seen[ix]=1;
        }
        for(int mask=ch&h;mask;mask&=mask-1)sgn=-sgn;
        dcomplex p=phases[(size_t)h*na+i];
        c.coefficient[k].r+=sgn*p.r;c.coefficient[k].i+=sgn*p.i;
      }
      double norm2=0;
      for(int k=0;k<c.n;k++){
        dcomplex p=c.coefficient[k];norm2+=p.r*p.r+p.i*p.i;
      }
      if(sqrt(norm2)<=eps*ng)continue;
      /* A transitive monomial orbit has at most one vector per character. */
      if(fabs(norm2-(double)ng*ng/c.n)>eps*ng*ng||count>=na)goto done;
      double inv=1/sqrt(norm2);
      for(int k=0;k<c.n;k++){
        c.coefficient[k].r*=inv;c.coefficient[k].i*=inv;
      }
      u[count++]=c;
    }
    if(count>before)blocks->end[blocks->n++]=count;
  }
  bad=count!=na||blocks->n<2;
done:
  free(maps);free(phases);free(seen);
  if(bad)blocks->n=0;
  return bad;
}

/* C3/C4 and D3/D4: diagonalize rotations and pair reflected sectors.
   Generator phases may be normalized by common scalars only. */
static int small_group_make(const CRPA_Little *l,CRPA_CharacterColumn *u,CRPA_GramBlocks *blocks)
{
  int ng=l->n,na=l->na,m=0,a=0,b=0,ops[8]={0},bad=1,count=0;
  const double eps=512*DBL_EPSILON,pi=acos(-1.0);
  int *map=NULL,*seen=NULL;dcomplex *ph=NULL;
  if(na<=0||(ng!=3&&ng!=4&&ng!=6&&ng!=8))return 1;
  m=(ng==3||ng==6)?3:4;
  for(int h=1;h<ng&&!a;h++){
    int k=0,n=0;
    do{k=l->product[h][k];n++;}while(k>0&&k<ng&&n<=m);
    if(k==0&&n==m)a=h;
  }
  if(!a)return 1;
  for(int h=1;h<m;h++)ops[h]=l->product[a][ops[h-1]];
  if(ng==2*m){
    for(int h=1;h<ng&&!b;h++){
      int in=0;for(int j=0;j<m;j++)in|=ops[j]==h;
      if(!in&&l->product[h][h]==0&&l->product[h][a]==l->product[ops[m-1]][h])b=h;
    }
    if(!b)return 1;
    for(int h=0;h<m;h++)ops[m+h]=l->product[b][ops[h]];
  }
  for(int h=0;h<ng;h++){
    if(ops[h]<0||ops[h]>=ng)return 1;
    for(int j=0;j<h;j++)if(ops[j]==ops[h])return 1;
    for(int i=0;i<na;i++)if(l->map[(size_t)ops[h]*na+i]<0||
      l->map[(size_t)ops[h]*na+i]>=na)return 1;
  }
  if((size_t)na>SIZE_MAX/(size_t)ng/sizeof(dcomplex))return 1;
  map=malloc((size_t)ng*na*sizeof(*map));ph=malloc((size_t)ng*na*sizeof(*ph));
  seen=malloc((size_t)na*sizeof(*seen));
  if(!map||!ph||!seen)goto done;
  const int *am=l->map+(size_t)a*na,*bm=l->map+(size_t)b*na;
  const dcomplex *ap=l->phase+(size_t)a*na,*bp=l->phase+(size_t)b*na;
  dcomplex z={1,0},w={1,0};int ix=0;
  for(int h=0;h<m;h++){z=sym_mul(ap[ix],z);ix=am[ix];}
  if(ix!=0||fabs(hypot(z.r,z.i)-1)>eps)goto done;
  double at=-atan2(z.i,z.r)/m;
  if(b){w=sym_mul(bp[bm[0]],bp[0]);double t=-0.5*atan2(w.i,w.r);w=(dcomplex){cos(t),sin(t)};}
  int ok=0;
  for(int root=0;root<m&&!ok;root++){
    double t=at+2*pi*root/m;z=(dcomplex){cos(t),sin(t)};ok=1;
    for(int i=0;i<na&&ok;i++){
      int j=i;dcomplex v={1,0};
      for(int h=0;h<m;h++){
        dcomplex p=sym_mul(z,ap[j]);
        if(fabs(hypot(p.r,p.i)-1)>eps){ok=0;break;}
        v=sym_mul(p,v);j=am[j];
      }
      if(j!=i||hypot(v.r-1,v.i)>eps)ok=0;
      if(b){
        dcomplex p=sym_mul(w,bp[i]),q=sym_mul(w,bp[bm[i]]);v=sym_mul(p,q);
        if(bm[bm[i]]!=i||fabs(hypot(p.r,p.i)-1)>eps||hypot(v.r-1,v.i)>eps)ok=0;
        j=i;v=(dcomplex){1,0};
        for(int h=0;h<2;h++){v=sym_mul(sym_mul(z,ap[j]),v);j=am[j];v=sym_mul(sym_mul(w,bp[j]),v);j=bm[j];}
        if(j!=i||hypot(v.r-1,v.i)>eps)ok=0;
      }
    }
  }
  if(!ok)goto done;
  for(int i=0;i<na;i++){map[i]=i;ph[i]=(dcomplex){1,0};}
  for(int h=1;h<m;h++)for(int i=0;i<na;i++){
    int j=map[(size_t)(h-1)*na+i];map[(size_t)h*na+i]=am[j];
    ph[(size_t)h*na+i]=sym_mul(sym_mul(z,ap[j]),ph[(size_t)(h-1)*na+i]);
  }
  if(b)for(int h=0;h<m;h++)for(int i=0;i<na;i++){
    int j=map[(size_t)h*na+i];map[(size_t)(m+h)*na+i]=bm[j];
    ph[(size_t)(m+h)*na+i]=sym_mul(sym_mul(w,bp[j]),ph[(size_t)h*na+i]);
  }
  for(int h=0;h<ng;h++){
    dcomplex scalar={0,0};
    for(int i=0;i<na;i++){
      size_t k=(size_t)h*na+i,t=(size_t)ops[h]*na+i;
      if(map[k]!=l->map[t])goto done;
      dcomplex v=sym_mul(l->phase[t],(dcomplex){ph[k].r,-ph[k].i});
      if(!i)scalar=v;
      if(fabs(hypot(v.r,v.i)-1)>eps||hypot(v.r-scalar.r,v.i-scalar.i)>eps)goto done;
    }
  }
  int base[8],sign[8],reflect[8],mate[8],id[8],ns=0;
  for(int k=0;k<m;k++){
    if(!b){base[ns]=k;sign[ns]=reflect[ns]=0;mate[ns++]=-1;}
    else if(k==0||2*k==m){
      for(int j=1;j>=-1;j-=2){base[ns]=k;sign[ns]=j;reflect[ns]=0;mate[ns++]=-1;}
    }else if(2*k<m){
      base[ns]=base[ns+1]=k;sign[ns]=sign[ns+1]=0;
      reflect[ns]=0;reflect[ns+1]=1;mate[ns]=ns+1;mate[ns+1]=ns;ns+=2;
    }
  }
  memset(blocks,0,sizeof(*blocks));
  for(int sec=0;sec<ns;sec++){
    int before=count;id[sec]=-1;memset(seen,0,(size_t)na*sizeof(*seen));
    for(int i=0;i<na;i++)if(!seen[i]){
      int orb[8],no=0,nv=0;dcomplex vlist[8][8]={0};
      for(int h=0;h<ng;h++){
        int j=map[(size_t)h*na+i],k=0;while(k<no&&orb[k]!=j)k++;
        if(k==no){orb[no++]=j;seen[j]=1;}
      }
      for(int seed=0;seed<no;seed++){
        dcomplex v[8]={0};
        for(int h=0;h<m;h++){
          double t=-2*pi*base[sec]*h/m;dcomplex c={cos(t),sin(t)};
          for(int f=0;f<(sign[sec]?2:1);f++){
            size_t k=(size_t)(h+f*m)*na+orb[seed];int j=0;
            while(j<no&&orb[j]!=map[k])j++;
            if(j==no)goto done;
            dcomplex p=sym_mul(c,ph[k]);int s=f?sign[sec]:1;
            v[j].r+=s*p.r;v[j].i+=s*p.i;
          }
        }
        /* Orthonormalize within the small G orbit, not the full matrix. */
        for(int pass=0;pass<2;pass++)for(int j=0;j<nv;j++){
          dcomplex dot={0,0};
          for(int k=0;k<no;k++){dcomplex p=sym_mul((dcomplex){vlist[j][k].r,-vlist[j][k].i},v[k]);dot.r+=p.r;dot.i+=p.i;}
          for(int k=0;k<no;k++){dcomplex p=sym_mul(vlist[j][k],dot);v[k].r-=p.r;v[k].i-=p.i;}
        }
        double norm=0;for(int k=0;k<no;k++)norm+=v[k].r*v[k].r+v[k].i*v[k].i;
        norm=sqrt(norm);if(norm<=eps*ng)continue;
        if(nv>=no||count>=na)goto done;
        CRPA_CharacterColumn c={0};c.n=no;
        for(int k=0;k<no;k++){
          dcomplex p={v[k].r/norm,v[k].i/norm};vlist[nv][k]=p;c.index[k]=orb[k];c.coefficient[k]=p;
          if(reflect[sec]){size_t t=(size_t)m*na+orb[k];c.index[k]=map[t];c.coefficient[k]=sym_mul(ph[t],p);}
        }
        nv++;u[count++]=c;
      }
    }
    if(count>before){id[sec]=blocks->n;blocks->end[blocks->n++]=count;}
  }
  if(count!=na||blocks->n<2)goto done;
  for(int sec=0;sec<ns;sec++)if(mate[sec]>=0){
    int k=id[sec],j=id[mate[sec]];if(k<0&&j<0)continue;
    if(k<0||j<0||blocks->end[k]-(k?blocks->end[k-1]:0)!=blocks->end[j]-(j?blocks->end[j-1]:0))goto done;
    blocks->partner[k]=j+1;
  }
  bad=0;
done:
  free(map);free(ph);free(seen);
  if(bad)memset(blocks,0,sizeof(*blocks));
  return bad;
}

static int character_fill_legacy(const CRPA_Grid2D *g,CRPA_DMat *B,
    const CRPA_ReciprocalTable *table,int np,const int *rows,
    const CRPA_ReciprocalG *gv,CRPA_ReciprocalG *localg,
    const CRPA_CharacterColumn *u)
{
  const int tile=16;
  if(!B->mc||!B->mr)return 0;
  if((size_t)B->ld>SIZE_MAX/(size_t)tile/sizeof(dcomplex))return 1;
  dcomplex *tmp=malloc((size_t)B->ld*tile*sizeof(*tmp));
  if(!tmp)return 1;
  int bad=0;
  for(int j=0;j<B->mc&&!bad;j+=tile){
    int n=B->mc-j,maxterm=0;if(n>tile)n=tile;
    for(int t=0;t<n;t++){
      const CRPA_CharacterColumn *c=u+col(g,j+t);
      if(c->n>maxterm)maxterm=c->n;
      memset(B->v+(size_t)(j+t)*B->ld,0,(size_t)B->mr*sizeof(dcomplex));
    }
    for(int h=0;h<maxterm&&!bad;h++){
      for(int t=0;t<n;t++){
        const CRPA_CharacterColumn *c=u+col(g,j+t);
        localg[t]=gv[c->index[h<c->n?h:0]];
      }
      bad=CRPA_ReciprocalFill(table,np,B->mr,rows,n,localg,B->ld,tmp);
      if(bad)break;
      #pragma omp parallel for schedule(static)
      for(int t=0;t<n;t++){
        const CRPA_CharacterColumn *c=u+col(g,j+t);
        if(h>=c->n)continue;
        for(int i=0;i<B->mr;i++){
          dcomplex *x=B->v+i+(size_t)(j+t)*B->ld;
          dcomplex y=sym_mul(tmp[i+(size_t)t*B->ld],c->coefficient[h]);
          x->r+=y.r;x->i+=y.i;
        }
      }
    }
  }
  free(tmp);return bad;
}

/* The original fills remain available if bounded orbit reuse fails. */
#define CRPA_ORBIT_FILL_TILE 64
#define CRPA_ORBIT_FILL_BUDGET ((size_t)64*1024*1024)
typedef struct {
  size_t old_columns,unique_columns,scratch;
  int calls;
} CRPA_OrbitFillStats;

static CRPA_CharacterColumn orbit_column(const CRPA_CharacterColumn *u,
                                        const CRPA_ParityColumn *p,int j)
{
  if(u)return u[j];
  CRPA_ParityColumn c=p[j];
  CRPA_CharacterColumn v={0};
  v.n=(c.i==c.j&&c.b.r==0&&c.b.i==0)?1:2;
  v.index[0]=c.i;v.coefficient[0]=(dcomplex){c.a,0};
  if(v.n==2){v.index[1]=c.j;v.coefficient[1]=c.b;}
  return v;
}

static int orbit_root(int *parent,int i)
{
  while(parent[i]!=i){
    parent[i]=parent[parent[i]];
    i=parent[i];
  }
  return i;
}

/* Reuse each needed G column once on this rank. Connected supports are
   subsets of the small little-group orbits, so a tile never splits one.
   No extra global matrix or process-column exchange is required. */
static int orbit_fill(const CRPA_Grid2D *g,CRPA_DMat *B,
    const CRPA_ReciprocalTable *table,int np,const int *rows,
    const CRPA_ReciprocalG *gv,const CRPA_CharacterColumn *u,
    const CRPA_ParityColumn *p,CRPA_OrbitFillStats *stats)
{
  const int ng=B->n,mc=B->mc;
  const size_t budget=CRPA_ORBIT_FILL_BUDGET;
  int cap=CRPA_ORBIT_FILL_TILE,bad=1;
  int *work=NULL,*parent,*head,*slot,*next,*order;
  dcomplex *tmp=NULL;
  CRPA_ReciprocalG gs[CRPA_ORBIT_FILL_TILE];
  int ids[CRPA_ORBIT_FILL_TILE];
  if(!mc||!B->mr)return 0;
  if(ng<=0||mc<0||B->ld<=0||(!u&&!p))return 1;
  const int maxorbit=ng<CRPA_GRAM_MAX_BLOCKS?ng:CRPA_GRAM_MAX_BLOCKS;
  const size_t fixed=sizeof(gs)+sizeof(ids);
  if((size_t)ng>(budget-fixed)/sizeof(int)/3)return 1;
  size_t bytes=3*(size_t)ng*sizeof(int)+fixed;
  if((size_t)mc>(budget-bytes)/sizeof(int)/2)return 1;
  bytes+=2*(size_t)mc*sizeof(int);
  if((size_t)B->ld>(budget-bytes)/sizeof(dcomplex))return 1;
  size_t colbytes=(size_t)B->ld*sizeof(dcomplex);
  size_t available=(budget-bytes)/colbytes;
  if(available<(size_t)cap)cap=(int)available;
  if(cap>ng)cap=ng;
  if(cap<maxorbit)return 1;
  work=malloc((3*(size_t)ng+2*(size_t)mc)*sizeof(*work));
  tmp=malloc((size_t)cap*colbytes);
  if(!work||!tmp)goto done;
  parent=work;head=parent+ng;slot=head+ng;next=slot+ng;order=next+mc;
  for(int i=0;i<ng;i++){parent[i]=i;head[i]=slot[i]=-1;}
  stats->scratch=bytes+(size_t)cap*colbytes;

  /* Union only the supports of the local output columns. */
  int maxt=0;
  for(int j=0;j<mc;j++){
    int k=col(g,j);
    if(k<0||k>=ng)goto done;
    CRPA_CharacterColumn c=orbit_column(u,p,k);
    if(c.n<=0||c.n>CRPA_GRAM_MAX_BLOCKS)goto done;
    for(int h=0;h<c.n;h++)if(c.index[h]<0||c.index[h]>=ng)goto done;
    for(int h=1;h<c.n;h++){
      int a=orbit_root(parent,c.index[0]),b=orbit_root(parent,c.index[h]);
      if(a!=b){if(a<b)parent[b]=a;else parent[a]=b;}
    }
    if(c.n>maxt)maxt=c.n;
    if(u&&((j+1)%16==0||j+1==mc)){
      int n=j%16+1;
      stats->old_columns+=(size_t)n*maxt;maxt=0;
    }
  }
  if(p)stats->old_columns=2*(size_t)mc;
  for(int j=0;j<mc;j++){
    CRPA_CharacterColumn c=orbit_column(u,p,col(g,j));
    int k=orbit_root(parent,c.index[0]);
    next[j]=head[k];head[k]=j;
  }

  /* Group complete supports into bounded batches of unique G columns. */
  for(int k=0;k<ng;){
    int n=0,nout=0;
    for(;k<ng;k++){
      if(head[k]<0)continue;
      if(cap-n<maxorbit)break;
      int before=n;
      for(int j=head[k];j>=0;j=next[j]){
        CRPA_CharacterColumn c=orbit_column(u,p,col(g,j));
        if(nout>=mc)goto done;
        order[nout++]=j;
        for(int h=0;h<c.n;h++){
          int i=c.index[h];
          if(slot[i]<0){
            if(n>=cap)goto done;
            slot[i]=n;ids[n]=i;gs[n++]=gv[i];
          }
        }
      }
      if(n-before>maxorbit)goto done;
    }
    if(!n)continue;
    if(CRPA_ReciprocalFill(table,np,B->mr,rows,n,gs,B->ld,tmp))goto done;
    stats->unique_columns+=(size_t)n;stats->calls++;

    /* Preserve the output descriptor and the original coefficient order. */
    #pragma omp parallel for schedule(static)
    for(int t=0;t<nout;t++){
      int j=order[t];
      CRPA_CharacterColumn c=orbit_column(u,p,col(g,j));
      dcomplex *x=B->v+(size_t)j*B->ld;
      if(p){
        const dcomplex *v=tmp+(size_t)slot[c.index[0]]*B->ld;
        for(int i=0;i<B->mr;i++){
          x[i].r=c.coefficient[0].r*v[i].r;
          x[i].i=c.coefficient[0].r*v[i].i;
        }
        if(c.n==2){
          v=tmp+(size_t)slot[c.index[1]]*B->ld;
          for(int i=0;i<B->mr;i++){
            dcomplex y=sym_mul(v[i],c.coefficient[1]);
            x[i].r+=y.r;x[i].i+=y.i;
          }
        }
      }else{
        memset(x,0,(size_t)B->mr*sizeof(*x));
        for(int h=0;h<c.n;h++){
          const dcomplex *v=tmp+(size_t)slot[c.index[h]]*B->ld;
          for(int i=0;i<B->mr;i++){
            dcomplex y=sym_mul(v[i],c.coefficient[h]);
            x[i].r+=y.r;x[i].i+=y.i;
          }
        }
      }
    }
    for(int i=0;i<n;i++)slot[ids[i]]=-1;
  }
  bad=0;
done:
  free(tmp);free(work);return bad;
}

/* All ranks use the same fallback decision; each legacy fill overwrites
   every local output column, including any partially constructed tile. */
static int symmetry_fill(const CRPA_Grid2D *g,CRPA_DMat *B,
    const CRPA_ReciprocalTable *table,int np,const int *rows,
    const CRPA_ReciprocalG *gv,CRPA_ReciprocalG *localg,
    const CRPA_CharacterColumn *u,const CRPA_ParityColumn *p,int root)
{
  CRPA_OrbitFillStats stats={0};
  int bad=orbit_fill(g,B,table,np,rows,gv,u,p,&stats);
  if(agreed(g->comm,bad)){
    if(g->rank==root){
      printf("[cRPA] G10 reciprocal orbit fill: fallback to legacy\n");
      fflush(stdout);
    }
    bad=u?character_fill_legacy(g,B,table,np,rows,gv,localg,u):
          parity_fill_legacy(g,B,table,np,rows,gv,localg,p);
    return agreed(g->comm,bad);
  }
  if(g->rank==root){
    printf("[cRPA] G10 reciprocal orbit fill: %s, root G columns %zu -> %zu, calls %d, scratch %.3f MiB\n",
      u?"character":"parity",stats.old_columns,stats.unique_columns,
      stats.calls,stats.scratch/1048576.0);
    fflush(stdout);
  }
  return 0;
}

static int gram_block(const CRPA_GramBlocks *b,int i)
{
  int k=0;while(k+1<b->n&&i>=b->end[k])k++;
  return k;
}

/* Compact dense blocks; reflected partners share one accumulator. */
static size_t gram_layout(const CRPA_GramBlocks *b,size_t off[CRPA_GRAM_MAX_BLOCKS])
{
  size_t n=0;
  for(int k=0,start=0;k<b->n;k++){
    int dim=b->end[k]-start,j=b->partner[k]-1;
    if(j>=0&&j<k)off[k]=off[j];
    else{off[k]=n;n+=(size_t)dim*dim;}
    start=b->end[k];
  }
  return n;
}

/* The residual reflection average is needed on distributed fallback. */
static int gram_mirror(const CRPA_GramBlocks *b,int na,CRPA_Little *l)
{
  int paired=0;for(int k=0;k<b->n;k++)paired|=b->partner[k]!=0;
  if(!paired)return 0;
  l->n=2;l->na=na;
  l->map=malloc((size_t)2*na*sizeof(*l->map));l->phase=malloc((size_t)2*na*sizeof(*l->phase));
  if(!l->map||!l->phase)return 1;
  for(int k=0,start=0;k<b->n;k++){
    int j=b->partner[k]-1,dest=j<0?start:(j?b->end[j-1]:0);
    for(int i=start;i<b->end[k];i++){l->map[i]=i;l->map[(size_t)na+i]=dest+i-start;l->phase[i]=l->phase[(size_t)na+i]=(dcomplex){1,0};}
    start=b->end[k];
  }
  return 0;
}

/* A transition-column layout uses the existing 1 x nr BLACS context.
   Keep the local Gram in FP64 and reduce only once per static response. */
#define CRPA_LOCAL_GRAM_BUDGET ((size_t)512*1024*1024)

static int local_gram_make(CRPA_Grid2D *g,CRPA_Grid2D *cg,int na,int nt,
                          CRPA_DMat *lx,dcomplex **gram,const CRPA_GramBlocks *blocks)
{
  size_t cap=CRPA_LOCAL_GRAM_BUDGET/sizeof(dcomplex);
  size_t nc=(size_t)CRPA_LocalSize(nt,cg->b,cg->ic,cg->pc);
  if(!nc)nc=1;
  size_t off[CRPA_GRAM_MAX_BLOCKS],ngram=gram_layout(blocks,off);
  /* Include compact Gram and redistributed transition columns. */
  int bad=na<=0||ngram>cap||nc>(cap-ngram)/(size_t)na;
  if(!bad){
    bad=alloc_mat(cg,na,nt,1,lx);
    if(!bad){
      *gram=calloc(ngram,sizeof(**gram));
      bad=!*gram;
    }
  }
  if(agreed(g->comm,bad)){
    free(lx->v);lx->v=NULL;
    free(*gram);*gram=NULL;
    return 1;
  }
  return 0;
}

static int static_gram_weights(const dcomplex *wt,int n)
{
  for(int t=0;t<n;t++)if(wt[t].r>0||wt[t].i!=0)return 0;
  return 1;
}

static void local_gram_update(const CRPA_Grid2D *cg,CRPA_DMat *lx,
                              dcomplex *gram,const dcomplex *wt,
                              int na,int ntr,const CRPA_GramBlocks *blocks,int nthreads)
{
  int nc=CRPA_LocalSize(ntr,cg->b,cg->ic,cg->pc);
  #pragma omp parallel for schedule(static)
  for(int j=0;j<nc;j++){
    double w=sqrt(-wt[col(cg,j)].r);
    for(int i=0;i<na;i++){
      dcomplex *x=lx->v+i+(size_t)j*lx->ld;
      x->r*=w;x->i*=w;
    }
  }
  if(!nc)return;
  /* This call is outside the AO OpenMP regions. Restore the old MKL
     policy immediately so threaded AO workers still use serial BLAS. */
  int saved=mkl_set_num_threads_local(nthreads);
  size_t off[CRPA_GRAM_MAX_BLOCKS];gram_layout(blocks,off);
  for(int k=0,start=0;k<blocks->n;k++){
    int n=blocks->end[k]-start;
    cblas_zherk(CblasColMajor,CblasLower,CblasNoTrans,n,nc,
                blocks->partner[k]?-0.5:-1.0,lx->v+start,lx->ld,1,gram+off[k],n);
    start=blocks->end[k];
  }
  mkl_set_num_threads_local(saved);
}

static int local_gram_finish(const CRPA_Grid2D *g,CRPA_DMat *P,dcomplex *gram,const CRPA_GramBlocks *blocks)
{
  size_t off[CRPA_GRAM_MAX_BLOCKS];
  size_t count=2*gram_layout(blocks,off);
  /* The workspace cap bounds this count below INT_MAX. */
  if(count>INT_MAX)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,gram,(int)count,MPI_DOUBLE,MPI_SUM,g->comm)!=MPI_SUCCESS)return 1;
  #pragma omp parallel for schedule(static)
  for(int j=0;j<P->mc;j++)for(int i=0;i<P->mr;i++){
    int a=row(g,i),b=col(g,j);
    if(a<b)continue;
    int k=gram_block(blocks,a);
    if(k!=gram_block(blocks,b))continue;
    int start=k?blocks->end[k-1]:0,n=blocks->end[k]-start;
    dcomplex z=gram[off[k]+a-start+(size_t)(b-start)*n],*p=P->v+i+(size_t)j*P->ld;
    p->r+=z.r;p->i+=z.i;
  }
  return 0;
}

/* Report the actual failing distributed solver and preserve collective exit. */
static int screening_info(const CRPA_Grid2D *g,const char *stage,int info,int n,int start)
{
  if(info!=0){
    fprintf(stderr,"[cRPA] %s failed rank=%d INFO=%d n=%d start=%d block=%d\n",
            stage,g->rank,info,n,start,g->b);
    fflush(stderr);
  }
  return agreed(g->comm,info!=0);
}

typedef struct {
  CRPA_Grid2D rows;
  CRPA_DMat a,b;
  dcomplex *local,*sum;
} CRPA_SelectedWork;

static int selected_make(CRPA_Grid2D *g,int count,int root,CRPA_SelectedWork *w)
{
  w->rows=*g;w->rows.ctxt=g->handle;
  Cblacs_gridinit(&w->rows.ctxt,"Row",g->nr,1);
  Cblacs_gridinfo(w->rows.ctxt,&w->rows.pr,&w->rows.pc,&w->rows.ir,&w->rows.ic);
  if((size_t)count>SIZE_MAX/sizeof(*w->local))return 1;
  w->local=malloc((size_t)count*sizeof(*w->local));
  if(g->rank==root)w->sum=malloc((size_t)count*sizeof(*w->sum));
  return w->rows.pr!=g->nr||w->rows.pc!=1||w->rows.ir!=g->rank||w->rows.ic!=0||
    !w->local||(g->rank==root&&!w->sum);
}

static void selected_free(CRPA_SelectedWork *w)
{
  free(w->a.v);free(w->b.v);free(w->local);free(w->sum);
  if(w->rows.ctxt>=0)Cblacs_gridexit(w->rows.ctxt);
}

static int reserve_rows(CRPA_Grid2D *rows,int m,int n,CRPA_DMat *a)
{
  if(a->v&&a->m>=m&&a->n==n)return 0;
  free(a->v);memset(a,0,sizeof(*a));
  return alloc_mat(rows,m,n,1,a);
}

/* Co-locate the compact pair columns by screening row, then reduce only
   the requested Hermitian products. Never form a pair-by-pair matrix. */
static int selected_products(CRPA_Grid2D *g,CRPA_SelectedWork *w,
    const CRPA_OutputSelection *sel,int m,CRPA_DMat *left,CRPA_DMat *right,
    int root,int add,dcomplex *out)
{
  int one=1,n=sel->ncol;
  int bad=reserve_rows(&w->rows,m,n,&w->a);
  if(left!=right)bad|=reserve_rows(&w->rows,m,n,&w->b);
  if(agreed(g->comm,bad))return 1;
  F77_NAME(pzgemr2d,PZGEMR2D)(&m,&n,left->v,&one,&one,left->d,
                            w->a.v,&one,&one,w->a.d,&g->ctxt);
  const CRPA_DMat *b=&w->a;
  if(left!=right){
    F77_NAME(pzgemr2d,PZGEMR2D)(&m,&n,right->v,&one,&one,right->d,
                              w->b.v,&one,&one,w->b.d,&g->ctxt);
    b=&w->b;
  }
  int nr=CRPA_LocalSize(m,w->rows.b,w->rows.ir,w->rows.pr);
  #pragma omp parallel for schedule(static)
  for(int j=0;j<sel->count;j++){
    const dcomplex *x=w->a.v+(size_t)sel->entry[j][0]*w->a.ld;
    const dcomplex *y=b->v+(size_t)sel->entry[j][1]*b->ld;
    double ar=0,ai=0;
    for(int k=0;k<nr;k++){
      ar+=x[k].r*y[k].r+x[k].i*y[k].i;
      ai+=x[k].r*y[k].i-x[k].i*y[k].r;
    }
    w->local[j]=(dcomplex){ar,ai};
  }
  bad=MPI_Reduce(w->local,w->sum,2*sel->count,MPI_DOUBLE,MPI_SUM,root,g->comm)!=MPI_SUCCESS;
  if(agreed(g->comm,bad))return 1;
  if(g->rank==root)for(int j=0;j<sel->count;j++){
    if(add){out[j].r+=w->sum[j].r;out[j].i+=w->sum[j].i;}
    else out[j]=w->sum[j];
  }
  return 0;
}

/* Accumulate only the bare CWF interaction from high-G tiles.
   All matrices use the existing 2D block-cyclic grid. */
enum { HT_SETUP, HT_ALLOC, HT_MAP, HT_FILL, HT_SYNC, HT_PROJECT, HT_GRAM, HT_FREE, HT_N };
static double ht_start(int detailed){return detailed?MPI_Wtime():0;}
static void ht_add(int detailed,double *elapsed,double start)
{
  if(detailed)*elapsed+=MPI_Wtime()-start;
}
static int ht_agreed(MPI_Comm comm,int bad,int detailed,double *elapsed)
{
  double start=ht_start(detailed);
  int all=agreed(comm,bad);
  ht_add(detailed,elapsed,start);
  return all;
}
/* Stage maxima are independent, not an additive critical path. No barriers. */
static int ht_report(CRPA_Grid2D *g,int root,int detailed,const char *path,const double *parts)
{
  if(!detailed)return 0;
  double max[HT_N];
  const char *name[HT_N]={"setup","alloc_plan","mapping","fill_kernel","agreement","project","gram_or_selected","free"};
  if(MPI_Reduce(parts,max,HT_N,MPI_DOUBLE,MPI_MAX,root,g->comm)!=MPI_SUCCESS)return 1;
  if(g->rank==root){
    printf("[cRPA] High-G detailed path=%s stage_s(root/max):",path);
    for(int i=0;i<HT_N;i++)printf(" %s=%.6f/%.6f",name[i],parts[i],max[i]);
    printf("\n");fflush(stdout);
  }
  return 0;
}
static int high_bare_legacy(CRPA_Grid2D *g,int np,int nf,CRPA_DMat *F,
    const CRPA_ReciprocalTable *table,int nh,const CRPA_ReciprocalG *high,
    CRPA_DMat *GH,int root,int detailed,double *parts)
{
  double stamp=ht_start(detailed);
  int bad=alloc_mat(g,nf,nf,1,GH);
  ht_add(detailed,parts+HT_ALLOC,stamp);
  if(ht_agreed(g->comm,bad,detailed,parts+HT_SYNC))return 1;
  for(int first=0;first<nh;){
    int n=nh-first;if(n>256)n=256;
    CRPA_DMat BH={0},DH={0};
    int *rows=NULL;CRPA_ReciprocalG *localg=NULL;
    stamp=ht_start(detailed);
    bad=alloc_mat(g,np,n,1,&BH);
    bad|=alloc_mat(g,n,nf,1,&DH);
    if(!bad){
      rows=malloc((size_t)(BH.mr?BH.mr:1)*sizeof(*rows));
      localg=malloc((size_t)(BH.mc?BH.mc:1)*sizeof(*localg));
      bad=!rows||!localg;
    }
    ht_add(detailed,parts+HT_ALLOC,stamp);
    if(!ht_agreed(g->comm,bad,detailed,parts+HT_SYNC)){
      stamp=ht_start(detailed);
      for(int i=0;i<BH.mr;i++)rows[i]=row(g,i);
      for(int j=0;j<BH.mc;j++)localg[j]=high[first+col(g,j)];
      ht_add(detailed,parts+HT_MAP,stamp);
      if(detailed){
        stamp=ht_start(detailed);
        CRPA_ReciprocalRows *plan=CRPA_ReciprocalRowsMake(table,np,BH.mr,rows);
        ht_add(detailed,parts+HT_ALLOC,stamp);
        stamp=ht_start(detailed);
        bad=!plan||CRPA_ReciprocalFillPrepared(plan,BH.mc,localg,BH.ld,BH.v);
        ht_add(detailed,parts+HT_FILL,stamp);
        stamp=ht_start(detailed);
        CRPA_ReciprocalRowsFree(plan);
        ht_add(detailed,parts+HT_FREE,stamp);
      }else bad=CRPA_ReciprocalFill(table,np,BH.mr,rows,BH.mc,localg,BH.ld,BH.v);
      if(!ht_agreed(g->comm,bad,detailed,parts+HT_SYNC)){
        stamp=ht_start(detailed);
        gemm('C','N',n,nf,np,&BH,F,0,&DH);
        ht_add(detailed,parts+HT_PROJECT,stamp);
        stamp=ht_start(detailed);
        gemm('C','N',nf,nf,n,&DH,&DH,1,GH);
        ht_add(detailed,parts+HT_GRAM,stamp);
      }else bad=1;
    }else bad=1;
    stamp=ht_start(detailed);
    free(rows);free(localg);free(BH.v);free(DH.v);
    ht_add(detailed,parts+HT_FREE,stamp);
    if(bad)return 1;
    first+=n;
  }
  return ht_report(g,root,detailed,"legacy256",parts);
}

/* Reuse the row plan and bounded block-cyclic workspaces over all high-G tiles. */
#define CRPA_HIGH_TILE_MAX 1024
#define CRPA_HIGH_TILE_BUDGET ((size_t)64*1024*1024)
static int high_tile_fits(const CRPA_Grid2D *g,int np,int nf,int n)
{
  size_t br=CRPA_LocalSize(np,g->b,g->ir,g->pr);
  size_t bc=CRPA_LocalSize(n,g->b,g->ic,g->pc);
  size_t dr=CRPA_LocalSize(n,g->b,g->ir,g->pr);
  size_t dc=CRPA_LocalSize(nf,g->b,g->ic,g->pc);
  if(!br)br=1;if(!bc)bc=1;if(!dr)dr=1;if(!dc)dc=1;
  size_t budget=CRPA_HIGH_TILE_BUDGET;
  if(bc>budget/sizeof(CRPA_ReciprocalG))return 0;
  budget-=bc*sizeof(CRPA_ReciprocalG);
  if(br>budget/sizeof(dcomplex)/bc)return 0;
  budget-=br*bc*sizeof(dcomplex);
  return dr<=budget/sizeof(dcomplex)/dc;
}

static int high_bare(CRPA_Grid2D *g,int np,int nf,CRPA_DMat *F,
    const CRPA_ReciprocalTable *table,int nh,const CRPA_ReciprocalG *high,
    CRPA_DMat *GH,int root,const CRPA_OutputSelection *selection,
    CRPA_SelectedWork *work,dcomplex *high_selected,int detailed)
{
  CRPA_DMat BH={0},DH={0};
  int *rows=NULL;
  CRPA_ReciprocalG *localg=NULL;
  CRPA_ReciprocalRows *plan=NULL;
  int local=nh<CRPA_HIGH_TILE_MAX?nh:CRPA_HIGH_TILE_MAX,tile=0,bad=0,tiles=0;
  double start=MPI_Wtime(),prepare=0,fill=0,project=0,gram=0,t;
  double parts[HT_N]={0},stamp=ht_start(detailed);
  CRPA_F2Stats f2={0};
  while(local>0&&!high_tile_fits(g,np,nf,local))local/=2;
  ht_add(detailed,parts+HT_SETUP,stamp);
  stamp=ht_start(detailed);
  if(MPI_Allreduce(&local,&tile,1,MPI_INT,MPI_MIN,g->comm)!=MPI_SUCCESS)return 1;
  ht_add(detailed,parts+HT_SYNC,stamp);
  if(!tile)goto fallback;
  stamp=ht_start(detailed);
  bad=alloc_mat(g,np,tile,1,&BH);
  bad|=alloc_mat(g,tile,nf,1,&DH);
  if(!bad){
    rows=malloc((size_t)(BH.mr?BH.mr:1)*sizeof(*rows));
    localg=malloc((size_t)(BH.mc?BH.mc:1)*sizeof(*localg));
    bad=!rows||!localg;
  }
  if(!bad){
    for(int i=0;i<BH.mr;i++)rows[i]=row(g,i);
    plan=CRPA_ReciprocalRowsMake(table,np,BH.mr,rows);
    bad=!plan;
  }
  ht_add(detailed,parts+HT_ALLOC,stamp);
  if(ht_agreed(g->comm,bad,detailed,parts+HT_SYNC))goto fallback;
  if(!selection){
    stamp=ht_start(detailed);
    bad=alloc_mat(g,nf,nf,1,GH);
    ht_add(detailed,parts+HT_ALLOC,stamp);
    if(ht_agreed(g->comm,bad,detailed,parts+HT_SYNC)){bad=1;goto done;}
  }
  prepare=MPI_Wtime()-start;
  for(int first=0;first<nh;){
    int n=nh-first;if(n>tile)n=tile;
    int nc=CRPA_LocalSize(n,g->b,g->ic,g->pc);
    t=MPI_Wtime();
    stamp=ht_start(detailed);
    for(int j=0;j<nc;j++)localg[j]=high[first+col(g,j)];
    ht_add(detailed,parts+HT_MAP,stamp);
    stamp=ht_start(detailed);
    bad=CRPA_ReciprocalFillPreparedStats(plan,nc,localg,BH.ld,BH.v,
        detailed&&g->rank==root?&f2:NULL);
    ht_add(detailed,parts+HT_FILL,stamp);
    if(ht_agreed(g->comm,bad,detailed,parts+HT_SYNC)){bad=1;goto done;}
    fill+=MPI_Wtime()-t;
    /* The full-capacity descriptors also describe the leading tail submatrix.
       Only the first n global columns/rows participate in these products. */
    t=MPI_Wtime();
    gemm('C','N',n,nf,np,&BH,F,0,&DH);
    double elapsed=MPI_Wtime()-t;
    project+=elapsed;
    if(detailed)parts[HT_PROJECT]+=elapsed;
    t=MPI_Wtime();
    if(selection){
      if(selected_products(g,work,selection,n,&DH,&DH,root,1,high_selected)){
        bad=1;goto done;
      }
    }else gemm('C','N',nf,nf,n,&DH,&DH,1,GH);
    elapsed=MPI_Wtime()-t;
    gram+=elapsed;
    if(detailed)parts[HT_GRAM]+=elapsed;
    tiles++;first+=n;
  }
  if(g->rank==root){
    size_t bytes=(BH.stride+DH.stride)*sizeof(dcomplex)+
      (size_t)(BH.mc?BH.mc:1)*sizeof(*localg);
    printf("[cRPA] H1 high-G tiles %d size %d, root tile workspace %.3f MiB, root phases s: prepare %.3f fill %.3f project %.3f Gram %.3f\n",
      tiles,tile,(double)bytes/(1024*1024),prepare,fill,project,gram);
    if(detailed){
      int nr,ngroup,ncenter;
      CRPA_ReciprocalRowsStats(plan,&nr,&ngroup,&ncenter);
      printf("[cRPA] F1 high-G root row plan: rows=%d cached_groups=%d cached_centers=%d\n",nr,ngroup,ncenter);
      printf("[cRPA] F2 high-G root blocks: calls=%lld columns=%lld f2_calls=%lld fallback_calls=%lld f2_columns=%lld f2_blocks=%lld shared_columns=%lld max_width=%d scratch_peak_bytes=%zu\n",
          f2.calls,f2.columns,f2.f2_calls,f2.fallback_calls,f2.f2_columns,f2.f2_blocks,
          f2.shared_columns,f2.max_width,f2.scratch_peak_bytes);
    }
    fflush(stdout);
  }
  goto done;
fallback:
  /* Fall back only before GH has been allocated or accumulated. */
  stamp=ht_start(detailed);
  CRPA_ReciprocalRowsFree(plan);
  free(rows);free(localg);free(BH.v);free(DH.v);
  ht_add(detailed,parts+HT_FREE,stamp);
  if(selection){
    if(g->rank==root)fprintf(stderr,"CRPA: cannot allocate bounded high-G workspace for selected output\n");
    return 1;
  }
  if(g->rank==root){printf("[cRPA] H1 high-G fallback to 256-column path\n");fflush(stdout);}
  return high_bare_legacy(g,np,nf,F,table,nh,high,GH,root,detailed,parts);
done:
  stamp=ht_start(detailed);
  CRPA_ReciprocalRowsFree(plan);
  free(rows);free(localg);free(BH.v);free(DH.v);
  ht_add(detailed,parts+HT_FREE,stamp);
  return bad?bad:ht_report(g,root,detailed,selection?"selected":"H1",parts);
}

static void add_high_bare(CRPA_DMat *G,const CRPA_DMat *GH)
{
  if(!GH->v)return;
  #pragma omp parallel for schedule(static)
  for(int j=0;j<G->mc;j++)for(int i=0;i<G->mr;i++){
    size_t p=i+(size_t)j*G->ld;
    G->v[p].r+=GH->v[p].r;G->v[p].i+=GH->v[p].i;
  }
}

/* Fetch runs of selected columns into the existing packed AO buffers.
   Destinations remain live until the enclosing batch is flushed. */
static void panel_get(const CRPA_CoeffPanels *p,int k,int nao,int nb,
                      const int *map,dcomplex *dst,MPI_Comm comm,
                      unsigned long long *rma,unsigned long long *local)
{
  int rank=p->target[k%p->nowner];
  size_t column=(size_t)nao*sizeof(dcomplex);
  MPI_Aint off=(MPI_Aint)(k/p->nowner)*nb*column;
  for(int n=0;n<nb;){
    if(map[n]<0){n++;continue;}
    int end=n+1;
    while(end<nb&&map[end]==map[n]+end-n)end++;
    int count=(int)((size_t)(end-n)*column);
    dcomplex *out=dst+(size_t)map[n]*nao;
    MPI_Aint src=off+(MPI_Aint)n*column;
    if(rank==p->rank){
      if(!p->local_base)MPI_Abort(comm,1);
      memcpy(out,(const unsigned char*)p->local_base+src,(size_t)count);
      *local+=(unsigned long long)count;
    }else{
      int rc=MPI_Get(out,count,MPI_BYTE,rank,src,count,MPI_BYTE,p->win);
      if(rc!=MPI_SUCCESS)MPI_Abort(comm,rc);
      *rma+=(unsigned long long)count;
    }
    n=end;
  }
}

static int panel_bcast(MPI_Comm comm,dcomplex *v,size_t n)
{
  unsigned char *p=(unsigned char*)v;
  size_t left=n*sizeof(*v);
  while(left){
    int count=left>INT_MAX?INT_MAX:(int)left;
    int rc=MPI_Bcast(p,count,MPI_BYTE,0,comm);
    if(rc!=MPI_SUCCESS)return 1;
    p+=count;left-=(size_t)count;
  }
  return 0;
}

static int response(CRPA_Grid2D *g,CRPA_Options *o,const CRPA_State *state,const int *kq,
                  const CRPA_Pair *pair,CRPA_DMat *B,int nfreq,const dcomplex *frequency,
                  dcomplex *bare,dcomplex *screened,const CRPA_AOPrepared *prep,const CRPA_Little *little,int split,
                  const CRPA_GramBlocks *multi,const CRPA_ReciprocalTable *table,
                  int nh,const CRPA_ReciprocalG *high,int detailed)
{
  CRPA_DMat F={0},FH={0},MH={0},MW={0},P={0},X={0},G={0},GH={0};
  CRPA_DMat bc={0},proj={0},lx={0};
  CRPA_SelectedWork work={0};work.rows.ctxt=-1;
  const CRPA_OutputSelection *selection=o->output;
  dcomplex *high_selected=NULL,*rot_l=NULL,*rot_r=NULL;
  dcomplex *local_gram=NULL;int local_backend=0,local_used=0;
  CRPA_SymWork sw={0};CRPA_Little mirror={0};int use_little=0;
  CRPA_Grid2D cg=*g,rg=*g;
  cg.ctxt=rg.ctxt=-1;
  dcomplex *buf=NULL,*ph=NULL,*scratch=NULL,*weights=NULL,*left=NULL,*right=NULL,*weight_window=NULL;
  int *piv=NULL,*selected=NULL,*lmap=NULL,*rmap=NULL;
  int kb=CRPA_K_BATCH,capacity=0;
  dcomplex *contract=NULL,*packed_phase=NULL,*fft_cache=NULL;
  int maxpair=0,use_blas=0,use_fft=0;
  const size_t contract_budget=(size_t)64*1024*1024;
  int nao=state[0].nao,nb2=0,nthreads=1;
  int ns=state[0].nspinor?2:1;
  if(nao<=0||nao>INT_MAX/2)return 1;
  int ncoef=ns*nao;
  const CRPA_CoeffPanels *panels=o->coeff_panels;
  MPI_Comm panel_node=MPI_COMM_NULL;
  int panel_rank=0;
#ifdef _OPENMP
  nthreads=omp_get_max_threads();
#endif
  int na=o->na,np=o->np,nf=selection?selection->ncol:o->nw*o->nw;
  int nb=state[0].nb,nt=o->block;
  CRPA_GramBlocks blocks={1,{na}};
  if(split>0){blocks.n=2;blocks.end[0]=split;blocks.end[1]=na;}
  if(multi&&multi->n>1)blocks=*multi;
  size_t gram_off[CRPA_GRAM_MAX_BLOCKS],gram_size=gram_layout(&blocks,gram_off);
  int local_nt=0;
  int tile=o->frequency_tile>0?o->frequency_tile:1,bad=0,info=0,one=1;
  if(tile>nfreq)tile=nfreq;
  if(ns==2&&(panels||(little&&little->n>1)||split||(multi&&multi->n>1)||
     o->symmetry!=CRPA_SYMMETRY_NONE))bad=1;
  if(panels&&(panels->state!=state||panels->nk!=o->nk||panels->nowner<=0||!panels->target||
      nao<=0||nb<=0||(size_t)nao>INT_MAX/sizeof(dcomplex)/(size_t)nb))bad=1;
  for(int iw=0;iw<nfreq;iw++){
    CRPA_Options oz=*o;oz.z=frequency[iw];
    if(CRPA_ValidateResponseStorage(&oz,state,kq,pair,panels!=NULL))bad=1;
  }
  if(agreed(g->comm,bad))return 1;
  nb2=nb*nb;
  if(nt>nb2)nt=nb2;
  if(!prep||prep->nr<=0||prep->ng<=0||!prep->rid||!prep->first||!prep->ao||!prep->R)return 1;
  if(kb>o->nk)kb=o->nk;
  /* Bound the additional projected-transition workspace per rank.
     A single k is always allowed, as in the original implementation. */
  size_t maxrows=(size_t)na/g->nr+g->b;
  size_t budget=(size_t)64*1024*1024/sizeof(dcomplex)/maxrows;
  while(kb>1&&(nb2>INT_MAX/kb||(size_t)nb2>budget/(size_t)kb))kb--;
  capacity=nb2*kb;nt*=kb;
  /* Bound the two redistributed transition buffers, not the physics. */
  size_t rows2=(size_t)na/g->pr+g->b;
  size_t cols2=contract_budget/(2*sizeof(dcomplex))/rows2;
  if(cols2>(size_t)g->b){
    size_t limit=(cols2-g->b)*(size_t)g->pc;
    if(limit>(size_t)capacity)limit=capacity;
    if(limit>(size_t)nt)nt=(int)limit;
  }
  size_t output=CRPA_OutputCount(o);
  if(!output||output>SIZE_MAX/(size_t)nfreq/sizeof(*buf))return 1;
  bad=alloc_mat(g,np,nf,1,&F);
  bad|=alloc_mat(g,na,nf,1,&FH);
  bad|=alloc_mat(g,na,nt,1,&MH);
  bad|=alloc_mat(g,na,nt,1,&MW);
  bad|=alloc_mat(g,na,na,tile,&P);
  bad|=alloc_mat(g,na,nf,1,&X);
  if(selection){
    if(selection->rotations){
      if(ncoef<=0||(size_t)ncoef>SIZE_MAX/(size_t)o->nw/sizeof(*rot_l))bad=1;
      else{
        size_t n=(size_t)ncoef*o->nw;
        rot_l=malloc(n*sizeof(*rot_l));rot_r=malloc(n*sizeof(*rot_r));
        bad|=!rot_l||!rot_r;
      }
    }
    bad|=selected_make(g,selection->count,o->root,&work);
    if(nh>0&&g->rank==o->root){
      high_selected=calloc(output,sizeof(*high_selected));bad|=!high_selected;
    }
  }else{
    bad|=alloc_mat(g,nf,nf,1,&G);
    size_t nbuf=output<CRPA_OUTPUT_TILE?output:CRPA_OUTPUT_TILE;
    buf=malloc(nbuf*sizeof(*buf));bad|=!buf;
  }
  if((size_t)prep->nr>SIZE_MAX/sizeof(*ph)/(size_t)kb)bad=1;
  else ph=malloc((size_t)prep->nr*kb*sizeof(*ph));
  if(P.mr>INT_MAX-g->b)bad=1;
  else piv=malloc((size_t)(P.mr+g->b)*sizeof(*piv));
  bad|=!ph||!piv;
  if(agreed(g->comm,bad)){bad=1;goto done;}
  double fstart=MPI_Wtime();
  if(g->rank==o->root){printf("[cRPA] CWF form factor started\n");fflush(stdout);}
  /* Each entry of F is accumulated once, on its owner, over the full k mesh. */
  int stride=selection&&selection->rotations?selection->rotation_stride:nf;
  const dcomplex unit={1,0},zero={0,0};
  for(int arm=0;arm<nf/stride;arm++){
    int lo=arm*stride,hi=lo+stride,has_columns=0;
    const dcomplex *u=selection&&selection->rotations?selection->rotations[arm]:NULL;
    for(int j=0;j<F.mc;j++)if(col(g,j)>=lo&&col(g,j)<hi){has_columns=1;break;}
    if(!has_columns||!F.mr)continue;
    for(int k=0;k<o->nk;k++){
      const CRPA_State *l=state+k,*r=state+kq[k];
      const dcomplex *lc=l->A,*rc=r->A;
      const dcomplex *pk=phases(prep,state,kq[k],ph);
      /* F uses conj(A_left) A_right. Both A U^H factors give F D^H,
         equivalent to D W D^H after the screened/bare inner product. */
      if(u){
        cblas_zgemm(CblasColMajor,CblasNoTrans,CblasConjTrans,
            ncoef,o->nw,o->nw,&unit,lc,ncoef,u,o->nw,&zero,rot_l,ncoef);
        cblas_zgemm(CblasColMajor,CblasNoTrans,CblasConjTrans,
            ncoef,o->nw,o->nw,&unit,rc,ncoef,u,o->nw,&zero,rot_r,ncoef);
        lc=rot_l;rc=rot_r;
      }
      #pragma omp parallel for schedule(static)
      for(int j=0;j<F.mc;j++){
        int jt=col(g,j);
        if(jt<lo||jt>=hi)continue;
        if(selection)jt=selection->pairs[jt];
        int a=jt%o->nw,c=jt/o->nw;
        for(int i=0;i<F.mr;i++){
          const CRPA_Pair *p=pair+row(g,i);
          dcomplex z=vertex(lc[p->mu+(size_t)a*ncoef],rc[p->nu+(size_t)c*ncoef],pk[prep->rid[row(g,i)]]);
          if(ns==2){
            dcomplex zz=vertex(lc[p->mu+nao+(size_t)a*ncoef],rc[p->nu+nao+(size_t)c*ncoef],pk[prep->rid[row(g,i)]]);
            z.r+=zz.r;z.i+=zz.i;
          }
          dcomplex *f=F.v+i+(size_t)j*F.ld;
          f->r+=l->weight*z.r;f->i+=l->weight*z.i;
        }
      }
    }
  }
  free(rot_l);free(rot_r);rot_l=rot_r=NULL;
  if(nh>0){
    double hstart=MPI_Wtime();
    if(high_bare(g,np,nf,&F,table,nh,high,&GH,o->root,selection,&work,high_selected,detailed)){
      bad=1;goto done;
    }
    if(g->rank==o->root){printf("[cRPA] High-G bare accumulation completed G=%d %.3f s\n",nh,MPI_Wtime()-hstart);fflush(stdout);}
  }
  gemm('C','N',na,nf,np,B,&F,0,&FH);
  free(F.v);F.v=NULL;
  if(selection){
    if(selected_products(g,&work,selection,na,&FH,&FH,o->root,0,bare)){bad=1;goto done;}
    if(high_selected)for(size_t j=0;j<output;j++){
      bare[j].r+=high_selected[j].r;bare[j].i+=high_selected[j].i;
    }
  }else{
    gemm('C','N',nf,nf,na,&FH,&FH,0,&G);
    add_high_bare(&G,&GH);
    if(gather(g,&G,o->root,bare,buf)){bad=1;goto done;}
  }
  if(g->rank==o->root)for(int iw=1;iw<nfreq;iw++)
    memcpy(bare+(size_t)iw*output,bare,output*sizeof(*bare));
  if(g->rank==o->root){printf("[cRPA] CWF form factor completed %.3f s\n",MPI_Wtime()-fstart);fflush(stdout);}
  /* Redistribute the factor once: each rank owns complete pair columns
     for its alpha indices. A second 1D grid owns the corresponding rows
     of the projected transition matrix. */
  cg.ctxt=g->handle;Cblacs_gridinit(&cg.ctxt,"Row",1,g->nr);
  Cblacs_gridinfo(cg.ctxt,&cg.pr,&cg.pc,&cg.ir,&cg.ic);
  rg.ctxt=g->handle;Cblacs_gridinit(&rg.ctxt,"Row",g->nr,1);
  Cblacs_gridinfo(rg.ctxt,&rg.pr,&rg.pc,&rg.ir,&rg.ic);
  bad=cg.pr!=1||cg.pc!=g->nr||cg.ir!=0||cg.ic!=g->rank||
      rg.pr!=g->nr||rg.pc!=1||rg.ir!=g->rank||rg.ic!=0;
  if(!bad)bad=alloc_mat(&cg,np,na,1,&bc);
  if(agreed(g->comm,bad)){bad=1;goto done;}
  F77_NAME(pzgemr2d,PZGEMR2D)(&np,&na,B->v,&one,&one,B->d,bc.v,&one,&one,bc.d,&g->ctxt);
  free(B->v);B->v=NULL;
  bad=alloc_mat(&rg,na,capacity,1,&proj);
  size_t dd=(size_t)nao*nao,dc=(size_t)nao*nb,cc=(size_t)nb2,per=0;
  if(dd>SIZE_MAX-dc||dd+dc>SIZE_MAX-cc)bad=1;
  else per=dd+dc+cc;
  if(nthreads<=0||!per||per>SIZE_MAX/sizeof(dcomplex)/(size_t)nthreads/(size_t)kb||
     dc>SIZE_MAX/sizeof(dcomplex)/(size_t)kb/(size_t)ns||
     (size_t)capacity>SIZE_MAX/sizeof(dcomplex)/(size_t)tile)bad=1;
  if(!bad){
    scratch=malloc(per*(size_t)nthreads*kb*sizeof(*scratch));
    weights=malloc((size_t)capacity*tile*sizeof(*weights));
    selected=malloc((size_t)capacity*sizeof(*selected));
    lmap=malloc((size_t)nb*sizeof(*lmap));rmap=malloc((size_t)nb*sizeof(*rmap));
    left=malloc(dc*(size_t)kb*ns*sizeof(*left));
    right=malloc(dc*(size_t)kb*ns*sizeof(*right));
    bad=!scratch||!weights||!selected||!lmap||!rmap||!left||!right||bc.mc!=proj.mr;
  }
  if(agreed(g->comm,bad)){bad=1;goto done;}
  if(panels){
    /* Physical nodes can host independent q groups; scope broadcasts to g->comm. */
    int rc=MPI_Comm_split_type(g->comm,MPI_COMM_TYPE_SHARED,g->rank,MPI_INFO_NULL,&panel_node);
    if(rc!=MPI_SUCCESS)MPI_Abort(g->comm,rc);
    rc=MPI_Comm_rank(panel_node,&panel_rank);
    if(rc!=MPI_SUCCESS)MPI_Abort(g->comm,rc);
  }
  /* Cache raw weights for four existing batches, without expanding the
     AO or projected-transition tiles. The selection buffers stay bounded. */
  const int window_batches=4;
  size_t weight_slots=(size_t)capacity*tile;
  if(nfreq==1&&frequency[0].r==0&&frequency[0].i==0&&
      weight_slots<=contract_budget/sizeof(dcomplex)/(window_batches+1))
    weight_window=malloc(weight_slots*window_batches*sizeof(*weight_window));
  if(agreed(g->comm,!weight_window)){free(weight_window);weight_window=NULL;}
  if(g->rank==o->root){
    printf("[cRPA] Polarization: batched AO contractions, rank %d, k batch %d, tile %d, nk %d, phase cache %s\n",
           na,kb,nt,o->nk,prep->ph?"on":"off");fflush(stdout);
  }
  if(little&&little->n>1){
    int fail=gram_mirror(&blocks,na,&mirror);
    if(!fail&&(blocks.n==1||mirror.n))fail=symwork_make(g,&P,&sw);
    use_little=!agreed(g->comm,fail);
    if(!use_little){symwork_free(&sw);little_free(&mirror);}
    if(g->rank==o->root){printf("[cRPA] little group: %d operations, k representatives %d/%d (%s)\n",
        little->n,little->nrep,o->nk,use_little?"on":"workspace fallback");fflush(stdout);}
  }
  int exchange=!use_little&&blocks.n==1&&prep->tr_k!=NULL;
  int nvisit=use_little?little->nrep:(exchange?o->nk/2+1:o->nk);
  double fft_start=MPI_Wtime();
  fft_cache=translation_fft(prep,state,o->nk,nvisit,&bc,contract_budget);
  use_fft=!agreed(g->comm,!fft_cache);
  if(!use_fft){free(fft_cache);fft_cache=NULL;}
  for(int ig=0;ig<prep->ng;ig++){
    int n=prep->first[ig+1]-prep->first[ig];if(n>maxpair)maxpair=n;
  }
  /* Pack only the nonzero translation entries of each AO pair. */
  size_t cap=contract_budget/sizeof(dcomplex);
  size_t cn=0,pn=0;
  if(!use_fft&&maxpair>0&&bc.mc>=8&&kb>=2&&
     (size_t)maxpair<=cap/(size_t)kb/(size_t)nthreads){
    pn=(size_t)maxpair*kb*nthreads;
    if((size_t)prep->ng<=(cap-pn)/(size_t)kb/(size_t)bc.mc){
      cn=(size_t)prep->ng*kb*bc.mc;
      contract=malloc(cn*sizeof(*contract));
      packed_phase=malloc(pn*sizeof(*packed_phase));
    }
  }
  use_blas=!use_fft&&!agreed(g->comm,!contract||!packed_phase);
  if(!use_blas){free(contract);free(packed_phase);contract=packed_phase=NULL;}
  if(g->rank==o->root){
    printf("[cRPA] Translation contraction: %s, transition tile %d, setup %.3f s\n",
           use_fft?"mesh FFT":use_blas?"sparse BLAS":"direct",nt,MPI_Wtime()-fft_start);
    fflush(stdout);
  }
  /* Only the single-frequency static path has a negative Gram form. */
  if(nfreq==1&&frequency[0].r==0&&frequency[0].i==0&&g->nr>1&&
     na>=g->b&&nt>=g->nr){
    /* The 1D layout has a separate budget; avoid splitting a k batch
       merely because the general 2D work buffers are smaller. */
    local_nt=capacity;
    local_backend=!local_gram_make(g,&cg,na,local_nt,&lx,&local_gram,&blocks);
    if(!local_backend&&local_nt>nt){
      local_nt=nt;
      local_backend=!local_gram_make(g,&cg,na,local_nt,&lx,&local_gram,&blocks);
    }
  }
  if(g->rank==o->root){
    if(local_backend)printf("[cRPA] Gram backend: local ZHERK, MKL threads %d, root workspace %.2f MiB (cap 512 MiB/rank)\n",nthreads,
        ((double)gram_size+lx.stride)*sizeof(dcomplex)/1048576.0);
    else printf("[cRPA] Gram backend: distributed (local workspace or static eligibility), MKL HERK threads %d\n",nthreads);
    if(local_backend)printf("[cRPA] Compact Gram elements %zu (dense %zu)\n",gram_size,(size_t)na*na);
    if(local_backend)printf("[cRPA] Local Gram transition tile %d (distributed tile %d)\n",local_nt,nt);
    fflush(stdout);
  }
  for(int base=0;base<nfreq;){
    int count=nfreq-base;if(count>tile)count=tile;
    double pstart=MPI_Wtime(),times[7]={0},max_times[7]={0};
    unsigned long long panel_bytes[3]={0}; /* MPI Get, direct load, broadcast payload. */
    int window_start=0,window_end=0,selection_calls=0;
    memset(P.v,0,P.stride*(size_t)count*sizeof(*P.v));
    for(int firstk=0;firstk<o->nk;){
      int nk=o->nk-firstk;if(nk>kb)nk=kb;
      double tick=MPI_Wtime();
      if(weight_window&&firstk==window_end){
        window_start=firstk;
        int nwin=o->nk-firstk;if(nwin>kb*window_batches)nwin=kb*window_batches;
        window_end=firstk+nwin;
        memset(weight_window,0,(size_t)nwin*nb2*tile*sizeof(*weight_window));
        /* Replicated states and the same k map define the same transitions
           on every rank; agree on errors before any window collective. */
        for(int k=window_start;k<window_end;k++){
          int partner=k,multiplicity=use_little?little->mult[k]:1;
          if(!multiplicity)continue;
          if(exchange&&prep->tr_k[k]>=0&&prep->tr_k[kq[k]]>=0)partner=prep->tr_k[kq[k]];
          if(k>partner)continue;
          if(partner!=k)multiplicity=2;
          const CRPA_State *l=state+k,*r=state+kq[k];
          for(int n=0;n<nb;n++)for(int m=0;m<nb;m++){
            if(zero_transition(o,l,r,n,m))continue;
            for(int iw=0;iw<count;iw++){
              CRPA_Options oz=*o;oz.z=frequency[base+iw];dcomplex w={0,0};
              bad|=CRPA_TransitionWeight(&oz,l,r,n,m,&w);
              w.r*=multiplicity;w.i*=multiplicity;
              weight_window[((size_t)(k-window_start)*nb2+n*nb+m)*tile+iw]=w;
            }
          }
        }
        double sync_start=MPI_Wtime();
        if(agreed(g->comm,bad)){bad=1;goto done;}
        times[5]+=MPI_Wtime()-sync_start;selection_calls++;
      }
      int active=0,nsel=0,offset[CRPA_K_BATCH+1]={0},right_index[CRPA_K_BATCH];
      int nl[CRPA_K_BATCH],nr[CRPA_K_BATCH];
      size_t lo[CRPA_K_BATCH],ro[CRPA_K_BATCH],npack_l=0,npack_r=0;
      unsigned long long previous_rma=panel_bytes[0];
      const dcomplex *pk[CRPA_K_BATCH];
      /* Form the union of nonzero columns before contracting any AO data. */
      for(int j=0;j<nk;j++){
        int k=firstk+j,partner=k;
        int multiplicity=use_little?little->mult[k]:1;
        if(!multiplicity)continue;
        if(exchange&&prep->tr_k[k]>=0&&prep->tr_k[kq[k]]>=0)partner=prep->tr_k[kq[k]];
        if(k>partner)continue;
        const CRPA_State *l=state+k,*r=state+kq[k];
        int begin=nsel,nleft=0,nright=0;
        for(int n=0;n<nb;n++)lmap[n]=rmap[n]=-1;
        for(int n=0;n<nb;n++)for(int m=0;m<nb;m++){
          if(!weight_window&&zero_transition(o,l,r,n,m))continue;
          int keep=0;
          for(int iw=0;iw<count;iw++){
            dcomplex w={0,0};
            if(weight_window)w=weight_window[((size_t)(k-window_start)*nb2+n*nb+m)*tile+iw];
            else{
              CRPA_Options oz=*o;oz.z=frequency[base+iw];
              bad|=CRPA_TransitionWeight(&oz,l,r,n,m,&w);
              if(partner!=k)multiplicity=2;
              w.r*=multiplicity;w.i*=multiplicity;
            }
            weights[(size_t)iw*capacity+nsel]=w;
            keep|=(w.r!=0||w.i!=0);
          }
          if(!keep)continue;
          if(lmap[n]<0){
            lmap[n]=nleft++;
            if(!panels)memcpy(left+(size_t)active*dc*ns+(size_t)lmap[n]*ncoef,
                   l->C+(size_t)n*ncoef,(size_t)ncoef*sizeof(*left));
          }
          if(rmap[m]<0){
            rmap[m]=nright++;
            if(!panels)memcpy(right+(size_t)active*dc*ns+(size_t)rmap[m]*ncoef,
                   r->C+(size_t)m*ncoef,(size_t)ncoef*sizeof(*right));
          }
          selected[nsel++]=n*nb+m;
        }
        if(nsel==begin)continue;
        lo[active]=panels?npack_l:(size_t)active*dc*ns;
        ro[active]=panels?npack_r:(size_t)active*dc*ns;
        if(panels){
          if(!panel_rank){
            double io=MPI_Wtime();
            panel_get(panels,k,nao,nb,lmap,left+npack_l,g->comm,panel_bytes,panel_bytes+1);
            panel_get(panels,kq[k],nao,nb,rmap,right+npack_r,g->comm,panel_bytes,panel_bytes+1);
            times[6]+=MPI_Wtime()-io;
          }
          npack_l+=(size_t)nleft*nao;
          npack_r+=(size_t)nright*nao;
        }
        for(int t=begin;t<nsel;t++){
          int ix=selected[t];
          selected[t]=lmap[ix/nb]+rmap[ix%nb]*nleft;
        }
        nl[active]=nleft;nr[active]=nright;
        right_index[active]=kq[k];
        pk[active]=phases(prep,state,kq[k],ph+(size_t)active*prep->nr);
        offset[++active]=nsel;
      }
      if(!weight_window){
        double sync_start=MPI_Wtime();
        if(agreed(g->comm,bad)){bad=1;goto done;}
        times[5]+=MPI_Wtime()-sync_start;selection_calls++;
      }
      times[0]+=MPI_Wtime()-tick;
      if(panels&&active){
        double io=MPI_Wtime();
        if(!panel_rank){
          if(panel_bytes[0]!=previous_rma){
            int rc=MPI_Win_flush_all(panels->win);
            if(rc!=MPI_SUCCESS)MPI_Abort(g->comm,rc);
          }
          panel_bytes[2]+=(unsigned long long)(npack_l+npack_r)*sizeof(dcomplex);
        }
        if(panel_bcast(panel_node,left,npack_l)||
           panel_bcast(panel_node,right,npack_r))MPI_Abort(g->comm,1);
        times[6]+=MPI_Wtime()-io;
      }
      if(nsel){
        tick=MPI_Wtime();
        if(use_blas){
          #pragma omp parallel for schedule(static)
          for(int ig=0;ig<prep->ng;ig++){
            int tid=0;
#ifdef _OPENMP
            tid=omp_get_thread_num();
#endif
            int start=prep->first[ig],n=prep->first[ig+1]-start;
            dcomplex *z=packed_phase+(size_t)tid*maxpair*kb;
            for(int j=0;j<active;j++)for(int i=0;i<n;i++)
              z[i+(size_t)j*n]=pk[j][prep->rid[start+i]];
            const dcomplex onez={1,0},zeroz={0,0};
            cblas_zgemm(CblasColMajor,CblasConjTrans,CblasNoTrans,
                bc.mc,active,n,&onez,bc.v+start,bc.ld,z,n,&zeroz,
                contract+(size_t)ig*kb*bc.mc,bc.mc);
          }
        }
        /* Reuse each factor element across the entire k batch, and use
           the precomputed AO/translation indices instead of pair structs. */
        #pragma omp parallel for schedule(static)
        for(int al=0;al<bc.mc;al++){
          int tid=0;
#ifdef _OPENMP
          tid=omp_get_thread_num();
#endif
          dcomplex *D=scratch+(size_t)tid*per*kb,*tmp=D+dd*kb,*out=tmp+dc*kb;
          memset(D,0,dd*(size_t)active*sizeof(*D));
          const dcomplex *colB=bc.v+(size_t)al*bc.ld;
          for(int ig=0;ig<prep->ng;ig++){
            size_t ix=prep->ao[ig];
            dcomplex sum[CRPA_K_BATCH]={{0,0}};
            if(use_fft){
              const dcomplex *z=fft_cache+((size_t)al*prep->ng+ig)*o->nk;
              for(int j=0;j<active;j++)sum[j]=z[right_index[j]];
            }else if(use_blas){
              for(int j=0;j<active;j++)sum[j]=contract[((size_t)ig*kb+j)*bc.mc+al];
            }else for(int ip=prep->first[ig];ip<prep->first[ig+1];ip++){
              dcomplex v=colB[ip];int rid=prep->rid[ip];
              for(int j=0;j<active;j++){
                dcomplex z=pk[j][rid];
                sum[j].r+=v.r*z.r+v.i*z.i;
                sum[j].i+=v.r*z.i-v.i*z.r;
              }
            }
            for(int j=0;j<active;j++){
              dcomplex *x=D+(size_t)j*dd+ix;
              x->r+=sum[j].r;x->i+=sum[j].i;
            }
          }
          project_batch(active,nao,ns,nl,nr,dd,dc,cc,D,tmp,out,left,right,lo,ro);
          for(int j=0;j<active;j++)for(int t=offset[j];t<offset[j+1];t++)
            proj.v[al+(size_t)t*proj.ld]=out[(size_t)j*cc+selected[t]];
        }
        times[1]+=MPI_Wtime()-tick;
        for(int first=0;first<nsel;){
          int limit=local_backend?local_nt:nt;
          int ntr=nsel-first;if(ntr>limit)ntr=limit;
          int from=first+1;
          if(local_backend){
            const dcomplex *wt=weights+first;
            if(static_gram_weights(wt,ntr)){
              tick=MPI_Wtime();
              F77_NAME(pzgemr2d,PZGEMR2D)(&na,&ntr,proj.v,&one,&from,proj.d,lx.v,&one,&one,lx.d,&g->ctxt);
              times[2]+=MPI_Wtime()-tick;tick=MPI_Wtime();
              local_gram_update(&cg,&lx,local_gram,wt,na,ntr,&blocks,nthreads);
              local_used=1;
              times[3]+=MPI_Wtime()-tick;
              first+=ntr;
              continue;
            }
            /* Preserve earlier tiles before returning to the general path. */
            tick=MPI_Wtime();
            if(local_used&&local_gram_finish(g,&P,local_gram,&blocks)){bad=1;goto done;}
            times[3]+=MPI_Wtime()-tick;
            free(local_gram);local_gram=NULL;
            free(lx.v);lx.v=NULL;
            local_backend=local_used=0;
            if(ntr>nt)ntr=nt;
            if(g->rank==o->root){
              printf("[cRPA] Gram fallback: nonpositive real weight condition failed; distributed path\n");
              fflush(stdout);
            }
          }
          tick=MPI_Wtime();
          F77_NAME(pzgemr2d,PZGEMR2D)(&na,&ntr,proj.v,&one,&from,proj.d,MH.v,&one,&one,MH.d,&g->ctxt);
          times[2]+=MPI_Wtime()-tick;tick=MPI_Wtime();
          for(int iw=0;iw<count;iw++){
            const dcomplex *wt=weights+(size_t)iw*capacity+first;
            int herk=frequency[base+iw].r==0&&frequency[base+iw].i==0;
            if(herk)herk=static_gram_weights(wt,ntr);
            #pragma omp parallel for schedule(static)
            for(int j=0;j<MH.mc;j++){
              int jt=col(g,j);if(jt>=ntr)continue;
              dcomplex w=wt[jt];
              if(herk){w.r=sqrt(-w.r);w.i=0;}
              for(int i=0;i<MH.mr;i++){
                size_t ix=i+(size_t)j*MH.ld;dcomplex z=MH.v[ix];
                MW.v[ix].r=w.r*z.r-w.i*z.i;MW.v[ix].i=w.r*z.i+w.i*z.r;
              }
            }
            CRPA_DMat pi=P;pi.v=P.v+(size_t)iw*P.stride;
            if(herk){
              /* Static P=-X X^H; only the lower triangle is used by POTRF. */
              char lower='L',normal='N';double minus=-1,plus=1;
              int saved=mkl_set_num_threads_local(nthreads);
              /* Preserve the old nonaligned ScaLAPACK fallback: only
                 local HERK is safe for arbitrary block origins. */
              int aligned=1;
              for(int k=0;k+1<blocks.n;k++)if(blocks.end[k]%g->b)aligned=0;
              if(aligned)for(int k=0,start=1;k<blocks.n;k++){
                int n=blocks.end[k]-start+1;
                F77_NAME(pzherk,PZHERK)(&lower,&normal,&n,&ntr,&minus,MW.v,&start,&one,MW.d,&plus,pi.v,&start,&start,pi.d);
                start=blocks.end[k]+1;
              }else F77_NAME(pzherk,PZHERK)(&lower,&normal,&na,&ntr,&minus,MW.v,&one,&one,MW.d,&plus,pi.v,&one,&one,pi.d);
              mkl_set_num_threads_local(saved);
            }else gemm('N','C',na,na,ntr,&MW,&MH,1,&pi);
          }
          times[3]+=MPI_Wtime()-tick;
          first+=ntr;
        }
      }
      int previous=firstk;firstk+=nk;
      if(g->rank==o->root&&(previous/1000!=firstk/1000||firstk==o->nk)){
        printf("[cRPA] Polarization k points %d/%d\n",firstk,o->nk);fflush(stdout);
      }
    }
    if(local_backend&&local_used){
      double tick=MPI_Wtime();
      if(local_gram_finish(g,&P,local_gram,&blocks)){bad=1;goto done;}
      double elapsed=MPI_Wtime()-tick;
      times[3]+=elapsed;
      if(g->rank==o->root){
        printf("[cRPA] Gram final reduction %.3f s\n",elapsed);fflush(stdout);
      }
    }
    double avg_start=MPI_Wtime();
    if(use_little||blocks.n>1)for(int iw=0;iw<count;iw++){
      CRPA_DMat pi=P;pi.v=P.v+(size_t)iw*P.stride;
      if(blocks.n>1){
        /* The full character-group average deletes cross-character blocks. */
        #pragma omp parallel for schedule(static)
        for(int j=0;j<pi.mc;j++)for(int i=0;i<pi.mr;i++)
          if(gram_block(&blocks,row(g,i))!=gram_block(&blocks,col(g,j)))pi.v[i+(size_t)j*pi.ld]=(dcomplex){0,0};
        if(use_little&&mirror.n&&!local_backend&&little_average(g,&pi,&mirror,&sw)){bad=1;goto done;}
      }else if(little_average(g,&pi,little,&sw)){bad=1;goto done;}
    }
    times[4]=MPI_Wtime()-avg_start;
    if(MPI_Reduce(times,max_times,panels?7:6,MPI_DOUBLE,MPI_MAX,o->root,g->comm)!=MPI_SUCCESS){bad=1;goto done;}
    if(panels){
      unsigned long long total[3]={0};
      if(MPI_Reduce(panel_bytes,total,3,MPI_UNSIGNED_LONG_LONG,MPI_SUM,o->root,g->comm)!=MPI_SUCCESS){
        bad=1;goto done;
      }
      if(g->rank==o->root)printf("[cRPA] Auxiliary KS panels: %llu MPI Get bytes, %llu direct bytes, %llu broadcast payload bytes, max panel I/O %.3f s\n",
                                total[0],total[1],total[2],max_times[6]);
    }
    if(g->rank==o->root){
      printf("[cRPA] Polarization phases (max rank s): select %.3f contract/project %.3f redistribute %.3f Gram %.3f symmetry %.3f\n",
             max_times[0],max_times[1],max_times[2],max_times[3],max_times[4]);
      printf("[cRPA] Selection collective (included in select, max rank s): %.3f\n",max_times[5]);
      printf("[cRPA] Selection collective calls %d (window batches %d)\n",selection_calls,weight_window?window_batches:1);
      printf("[cRPA] Polarization completed %.3f s; screening started\n",MPI_Wtime()-pstart);fflush(stdout);
    }
    /* PZPOTRF/PZPOTRS require block-aligned submatrix origins.
       Retain the zero cross-parity blocks and use the full solver otherwise. */
    int solve_split=blocks.n>1;
    for(int k=0;k+1<blocks.n;k++)if(blocks.end[k]%g->b)solve_split=0;
    if(blocks.n>1&&g->rank==o->root){
      printf("[cRPA] Block screening: %s (%d blocks)\n",solve_split?"aligned":"full solver",blocks.n);
      fflush(stdout);
    }
    for(int iw=0;iw<count;iw++){
      CRPA_DMat pi=P;pi.v=P.v+(size_t)iw*P.stride;
      #pragma omp parallel for reduction(|:bad) schedule(static)
      for(int j=0;j<pi.mc;j++)for(int i=0;i<pi.mr;i++){
        dcomplex *z=pi.v+i+(size_t)j*pi.ld;
        z->r=(row(g,i)==col(g,j)?1.0:0.0)-z->r;z->i=-z->i;
        if(!isfinite(z->r)||!isfinite(z->i))bad=1;
      }
      if(agreed(g->comm,bad)){bad=1;goto done;}
      memcpy(X.v,FH.v,X.stride*sizeof(*X.v));
      if(frequency[base+iw].r==0&&frequency[base+iw].i==0){
        char lower='L';
        if(solve_split){
          for(int k=0,start=1;k<blocks.n;k++){
            int n=blocks.end[k]-start+1;
            F77_NAME(pzpotrf,PZPOTRF)(&lower,&n,pi.v,&start,&start,pi.d,&info);
            if(screening_info(g,"PZPOTRF block",info,n,start)){bad=1;goto done;}
            F77_NAME(pzpotrs,PZPOTRS)(&lower,&n,&nf,pi.v,&start,&start,pi.d,X.v,&start,&one,X.d,&info);
            if(screening_info(g,"PZPOTRS block",info,n,start)){bad=1;goto done;}
            start=blocks.end[k]+1;
          }
        }else{
          F77_NAME(pzpotrf,PZPOTRF)(&lower,&na,pi.v,&one,&one,pi.d,&info);
          if(screening_info(g,"PZPOTRF full",info,na,one)){bad=1;goto done;}
          F77_NAME(pzpotrs,PZPOTRS)(&lower,&na,&nf,pi.v,&one,&one,pi.d,X.v,&one,&one,X.d,&info);
          if(screening_info(g,"PZPOTRS full",info,na,one)){bad=1;goto done;}
        }
      }else{
        F77_NAME(pzgesv,PZGESV)(&na,&nf,pi.v,&one,&one,pi.d,piv,X.v,&one,&one,X.d,&info);
        if(screening_info(g,"PZGESV",info,na,one)){bad=1;goto done;}
      }
      dcomplex *out=g->rank==o->root?screened+(size_t)(base+iw)*output:NULL;
      if(selection){
        if(selected_products(g,&work,selection,na,&FH,&X,o->root,0,out)){bad=1;goto done;}
        if(high_selected)for(size_t j=0;j<output;j++){
          out[j].r+=high_selected[j].r;out[j].i+=high_selected[j].i;
        }
      }else{
        gemm('C','N',nf,nf,na,&FH,&X,0,&G);
        add_high_bare(&G,&GH);
        if(gather(g,&G,o->root,out,buf)){bad=1;goto done;}
      }
    }
    if(g->rank==o->root){printf("[cRPA] Screening completed\n");fflush(stdout);}
    base+=count;
  }
done:
  if(panel_node!=MPI_COMM_NULL)MPI_Comm_free(&panel_node);
  selected_free(&work);free(high_selected);free(rot_l);free(rot_r);
  free(F.v);free(FH.v);free(MH.v);free(MW.v);free(P.v);free(X.v);free(G.v);free(GH.v);
  free(bc.v);free(proj.v);free(lx.v);free(local_gram);free(scratch);free(weights);free(weight_window);free(selected);
  free(left);free(right);free(lmap);free(rmap);
  free(contract);free(packed_phase);free(fft_cache);
  if(rg.ctxt>=0)Cblacs_gridexit(rg.ctxt);
  if(cg.ctxt>=0)Cblacs_gridexit(cg.ctxt);
  free(buf);free(ph);free(piv);symwork_free(&sw);little_free(&mirror);
  return bad;
}

int CRPA_DistributedQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_Pair *pair,const CRPA_AO *ao,
              const double a[3][3],const double b[3][3],const double q[3],
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened,CRPA_CoulombCache *cache,
              const CRPA_AOPrepared *prep)
{
  CRPA_Grid2D g={0};CRPA_DMat v={0},B={0};
  int *rows=NULL,*cols=NULL,bad=0;
  g.comm=comm;g.handle=g.ctxt=-1;
  MPI_Comm_rank(comm,&g.rank);MPI_Comm_size(comm,&g.nr);
  bad=!ewald||opt.np<=0||opt.solver_block<=0||nfreq<=0||!state||!pair||!frequency||
      !isfinite(cutoff)||cutoff<0||!isfinite(opt.chol_trace_tol)||opt.chol_trace_tol<0||
      (opt.chol_trace_tol>0&&(cutoff<=0||opt.chol_trace_tol>cutoff))||opt.root<0||opt.root>=g.nr||
      opt.response||(g.rank==opt.root&&(!bare||!screened))||sizeof(dcomplex)!=2*sizeof(double);
  if(!bad&&opt.coeff_panels){
    bad=opt.symmetry!=CRPA_SYMMETRY_COVARIANT||!ewald->reciprocal||ewald->reciprocal_cholesky;
    for(int iw=0;!bad&&iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0)bad=1;
  }
  if(!bad&&opt.output){
    const CRPA_OutputSelection *selection=opt.output;
    bad=(opt.symmetry!=CRPA_SYMMETRY_NONE&&opt.symmetry!=CRPA_SYMMETRY_COVARIANT)||
        !ewald->reciprocal||ewald->reciprocal_cholesky||
        opt.nw<=0||opt.nw>46340||selection->count<=0||selection->count>INT_MAX/2||
        selection->ncol<=0||!selection->pairs||!selection->entry||
        (selection->rotations&&(selection->rotation_stride<=0||
                                selection->ncol%selection->rotation_stride));
    for(int j=0;!bad&&j<selection->ncol;j++)
      if(selection->pairs[j]<0||selection->pairs[j]>=opt.nw*opt.nw)bad=1;
    for(int j=0;!bad&&j<selection->count;j++)for(int k=0;k<2;k++)
      if(selection->entry[j][k]<0||selection->entry[j][k]>=selection->ncol)bad=1;
  }
  if(agreed(comm,bad))return 1;
  g.b=opt.solver_block;if(g.b>opt.np)g.b=opt.np;
  CRPA_GridShape(g.nr,&g.pr,&g.pc);
  g.handle=Csys2blacs_handle(comm);g.ctxt=g.handle;
  Cblacs_gridinit(&g.ctxt,"Row",g.pr,g.pc);
  Cblacs_gridinfo(g.ctxt,&g.pr,&g.pc,&g.ir,&g.ic);
  bad=g.pr<=0||g.pc<=0||g.ir<0||g.ic<0||g.rank!=g.ir*g.pc+g.ic;
  if(agreed(comm,bad)){bad=1;goto done;}
  if(ewald->reciprocal&&!ewald->reciprocal_cholesky){
    CRPA_ReciprocalG *gv=NULL,*localg=NULL,*high=NULL;int ng=0,nh=0;
    double start=MPI_Wtime();
    if(g.rank==opt.root){printf("[cRPA] Reciprocal Coulomb factor started\n");fflush(stdout);}
    bad=!ewald->table||CRPA_ReciprocalList(a,b,q,ewald->cutoff_ry,&ng,&gv);
    if(!bad&&CRPA_DielectricReduced(ewald)){
      int full=ng,nl=0;
      for(int j=0;j<full;j++)if(CRPA_ReciprocalInside(gv+j,ewald->dielectric_cutoff_ry))nl++;
      nh=full-nl;
      if(!nl){
        if(g.rank==opt.root)fprintf(stderr,"CRPA: empty dielectric G basis at q=(%.9g %.9g %.9g)\n",q[0],q[1],q[2]);
        bad=1;
      }else if(nh>0){
        high=malloc((size_t)nh*sizeof(*high));bad=!high;
        if(!bad){
          int low=0,h=0;
          for(int j=0;j<full;j++){
            if(CRPA_ReciprocalInside(gv+j,ewald->dielectric_cutoff_ry))gv[low++]=gv[j];
            else high[h++]=gv[j];
          }
          ng=nl;
        }
      }
      if(!bad&&g.rank==opt.root){
        printf("[cRPA] Dielectric basis: G_full=%d G_screen=%d G_bare_only=%d\n",full,ng,nh);fflush(stdout);
      }
    }
    if(!bad)bad=alloc_mat(&g,opt.np,ng,1,&B);
    if(!bad){
      rows=malloc((size_t)(B.mr?B.mr:1)*sizeof(*rows));
      localg=malloc((size_t)(B.mc?B.mc:1)*sizeof(*localg));bad=!rows||!localg;
    }
    CRPA_Little little={0};int split=0;CRPA_GramBlocks multi={0};
    if(!agreed(comm,bad)&&prep->spatial){
      int fail=little_make(prep->spatial,q,ng,gv,&little);
      if(agreed(comm,fail))little_free(&little);
    }
    if(!agreed(comm,bad)){
      CRPA_ParityColumn *u=NULL;
      for(int i=0;i<B.mr;i++)rows[i]=row(&g,i);
      int static_only=1;
      for(int iw=0;iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0)static_only=0;
      if(little.n==2&&static_only){
        u=malloc((size_t)ng*sizeof(*u));
        if(agreed(comm,!u||parity_make(&little,u,&split)))split=0;
        if(split>0&&symmetry_fill(&g,&B,ewald->table,opt.np,rows,gv,localg,NULL,u,opt.root))split=0;
        free(u);
      }
      if(static_only&&(little.n==4||little.n==8)){
        CRPA_CharacterColumn *c=malloc((size_t)ng*sizeof(*c));
        if(agreed(comm,!c||character_make(&little,c,&multi)))multi.n=0;
        if(multi.n>1&&symmetry_fill(&g,&B,ewald->table,opt.np,rows,gv,localg,c,NULL,opt.root))multi.n=0;
        free(c);
        if(multi.n>1&&g.rank==opt.root){
          printf("[cRPA] Commuting little-group blocks (%d operations):",little.n);
          for(int k=0,start=0;k<multi.n;k++){
            printf(" %d",multi.end[k]-start);start=multi.end[k];
          }
          printf("\n");fflush(stdout);
        }
      }
      if(static_only&&!split&&multi.n<=1&&(little.n==3||little.n==4||little.n==6||little.n==8)){
        CRPA_CharacterColumn *c=malloc((size_t)ng*sizeof(*c));
        if(agreed(comm,!c||small_group_make(&little,c,&multi)))memset(&multi,0,sizeof(multi));
        if(multi.n>1&&symmetry_fill(&g,&B,ewald->table,opt.np,rows,gv,localg,c,NULL,opt.root))memset(&multi,0,sizeof(multi));
        free(c);
        if(multi.n>1&&g.rank==opt.root){
          printf("[cRPA] Small-group irrep blocks (%d operations):",little.n);
          for(int k=0,start=0;k<multi.n;k++){printf(" %d",multi.end[k]-start);start=multi.end[k];}
          printf("; partners:");
          for(int k=0;k<multi.n;k++)printf(" %d",multi.partner[k]);
          printf("\n");fflush(stdout);
        }
      }
      if(!split&&multi.n<=1){
        for(int j=0;j<B.mc;j++)localg[j]=gv[col(&g,j)];
        bad=CRPA_ReciprocalFill(ewald->table,opt.np,B.mr,rows,B.mc,localg,B.ld,B.v);
      }else if(split>0&&g.rank==opt.root){
        printf("[cRPA] Order-two little-group blocks %d + %d\n",split,ng-split);fflush(stdout);
      }
    }else bad=1;
    free(gv);free(localg);free(rows);rows=NULL;
    if(agreed(comm,bad)){little_free(&little);free(high);bad=1;goto done;}
    opt.na=ng;
    if(g.rank==opt.root){printf("[cRPA] Reciprocal Coulomb factor completed G=%d %.3f s\n",ng,MPI_Wtime()-start);fflush(stdout);}
    bad=response(&g,&opt,state,kq,pair,&B,nfreq,frequency,bare,screened,prep,&little,split,&multi,ewald->table,nh,high,ewald->timing_detailed);
    little_free(&little);free(high);goto done;
  }
  if(ewald->reciprocal&&opt.chol_trace_tol<=0){bad=1;goto done;}
  if(opt.chol_trace_tol>0){
    if(factor_pivoted(&g,&opt,pair,ao,a,b,q,orbital,ctx,ewald,&B,cache)){bad=1;goto done;}
    bad=response(&g,&opt,state,kq,pair,&B,nfreq,frequency,bare,screened,prep,NULL,0,NULL,NULL,0,NULL,0);
    goto done;
  }
  bad=alloc_mat(&g,opt.np,opt.np,1,&v);
  rows=malloc((size_t)(v.mr?v.mr:1)*sizeof(*rows));
  cols=malloc((size_t)(v.mc?v.mc:1)*sizeof(*cols));
  bad|=!rows||!cols;
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int i=0;i<v.mr;i++)rows[i]=row(&g,i);
  for(int j=0;j<v.mc;j++)cols[j]=col(&g,j);
  bad=CRPA_CoulombTile(opt.np,pair,ao,a,b,q,orbital,ctx,ewald,v.mr,v.mc,v.ld,rows,cols,v.v,cache);
  if(agreed(comm,bad)){bad=1;goto done;}
  free(rows);rows=NULL;free(cols);cols=NULL;
  if(factor(&g,&v,cutoff,&B,&opt.na)){bad=1;goto done;}
  bad=response(&g,&opt,state,kq,pair,&B,nfreq,frequency,bare,screened,prep,NULL,0,NULL,NULL,0,NULL,0);
done:
  free(rows);free(cols);free(v.v);free(B.v);
  if(g.ctxt>=0)Cblacs_gridexit(g.ctxt);
  if(g.handle>=0)Cfree_blacs_system_handle(g.handle);
  return bad;
}
#else
int CRPA_DistributedQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_Pair *pair,const CRPA_AO *ao,
              const double a[3][3],const double b[3][3],const double q[3],
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened,CRPA_CoulombCache *cache,
              const CRPA_AOPrepared *prep)
{
  (void)comm;(void)opt;(void)state;(void)kq;(void)pair;(void)ao;(void)a;(void)b;(void)q;
  (void)orbital;(void)ctx;(void)ewald;(void)cutoff;(void)nfreq;(void)frequency;
  (void)bare;(void)screened;(void)cache;(void)prep;return 1;
}
#endif
