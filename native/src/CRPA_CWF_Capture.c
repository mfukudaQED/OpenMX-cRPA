#include "CRPA_CWF_Capture.h"
#include "CRPA_Dist_Internal.h"
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int fits(size_t a,size_t b,size_t c,size_t bytes)
{
  return a&&b&&c&&a<=SIZE_MAX/b/c/bytes;
}

void CRPA_SpatialRelease(CRPA_Spatial *p)
{
  if(!p)return;
  for(int i=0;i<p->n;i++){free(p->op[i].U);free(p->op[i].kmap);}
  free(p->op);free(p);
}

void CRPA_CaptureFree(CRPA_Capture *c)
{
  if(!c)return;
  if(c->shared){
    MPI_Win_unlock_all(c->coeff_win);
    MPI_Win_free(&c->coeff_win);
    if(c->node_rank==0)MPI_Comm_free(&c->leaders);
    MPI_Comm_free(&c->node);
  }else{free(c->C);free(c->A);}
  CRPA_SpatialRelease(c->generated);
  free(c->state);free(c->E);free(c->f);free(c->df);
  free(c->d);free(c->kcoord);free(c->owners);free(c->seen);free(c->expected);memset(c,0,sizeof(*c));
}

/* Collective MPI failures are not recoverable inside the capture schedule. */
static void mpi_require(MPI_Comm comm,int status)
{
  if(status!=MPI_SUCCESS)MPI_Abort(comm,status);
}

static int capture_alloc(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  CRPA_Capture c={0};
  int shared=comm!=MPI_COMM_NULL,bad=0,all=0;
  size_t nc,na,total;
  if(!out||nk<=0||nao<=0||nb<=0||nw<=0||nb>nao||nw>nb||
     !fits(nk,nao,nb,sizeof(dcomplex))||!fits(nk,nao,nw,sizeof(dcomplex))||
     !fits(nk,nb,1,sizeof(double))||!fits(nk,1,1,sizeof(CRPA_State))||!fits(nk,3,1,sizeof(double)))return 1;
  c.nk=nk;c.nao=nao;c.nb=nb;c.nw=nw;
  c.state=calloc((size_t)nk,sizeof(*c.state));
  nc=(size_t)nk*nao*nb;na=(size_t)nk*nao*nw;
  if(nc>SIZE_MAX-na||(nc+na)>PTRDIFF_MAX/sizeof(dcomplex))bad=1;
  total=bad?0:nc+na;
  if(!shared&&!bad){c.C=calloc(nc,sizeof(*c.C));c.A=calloc(na,sizeof(*c.A));}
  c.E=calloc((size_t)nk*nb,sizeof(*c.E));
  c.f=malloc((size_t)nk*nb*sizeof(*c.f));
  c.df=malloc((size_t)nk*nb*sizeof(*c.df));
  c.d=calloc((size_t)nk*nb,sizeof(*c.d));
  c.kcoord=calloc((size_t)nk*3,sizeof(*c.kcoord));
  c.owners=calloc((size_t)nk,sizeof(*c.owners));
  c.seen=calloc((size_t)nk,sizeof(*c.seen));
  c.expected=calloc((size_t)nk,sizeof(*c.expected));
  bad|=!c.state||(!shared&&(!c.C||!c.A))||!c.E||!c.f||!c.df||!c.d||!c.kcoord||!c.owners||!c.seen||!c.expected;
  if(shared){
    mpi_require(comm,MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
    bad=all;
  }
  if(bad){CRPA_CaptureFree(&c);return 1;}
  if(shared){
    int nr,unit,rank;
    MPI_Aint bytes=(MPI_Aint)(total*sizeof(dcomplex)),got=0;
    void *base=NULL;
    mpi_require(comm,MPI_Comm_rank(comm,&rank));
    mpi_require(comm,MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&c.node));
    mpi_require(comm,MPI_Comm_rank(c.node,&c.node_rank));
    mpi_require(comm,MPI_Comm_size(c.node,&nr));
    mpi_require(comm,MPI_Comm_split(comm,c.node_rank==0?0:MPI_UNDEFINED,rank,&c.leaders));
    mpi_require(comm,MPI_Win_allocate_shared(c.node_rank==0?bytes:0,1,MPI_INFO_NULL,c.node,&base,&c.coeff_win));
    mpi_require(comm,MPI_Win_shared_query(c.coeff_win,0,&got,&unit,&base));
    if(!base||got<bytes)MPI_Abort(comm,1);
    c.shared=1;c.C=(dcomplex*)base;c.A=c.C+nc;
    mpi_require(comm,MPI_Win_lock_all(0,c.coeff_win));
    /* Parallel first touch; no rank initializes another rank's slice. */
    size_t lo=(total/nr)*c.node_rank+(size_t)(c.node_rank<total%nr?c.node_rank:total%nr);
    size_t count=total/nr+(c.node_rank<total%nr);
    memset(c.C+lo,0,count*sizeof(dcomplex));
    mpi_require(comm,MPI_Win_sync(c.coeff_win));
    mpi_require(comm,MPI_Barrier(c.node));
    mpi_require(comm,MPI_Win_sync(c.coeff_win));
  }
  for(int k=0;k<nk;k++){
    CRPA_State *s=c.state+k;
    s->nao=nao;s->nb=nb;s->nw=nw;s->weight=1.0/nk;
    s->C=c.C+(size_t)k*nao*nb;s->A=c.A+(size_t)k*nao*nw;
    s->E=c.E+(size_t)k*nb;s->f=c.f+(size_t)k*nb;
    s->df=c.df+(size_t)k*nb;s->d=c.d+(size_t)k*nb;
  }
  *out=c;return 0;
}

int CRPA_CaptureAlloc(int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  return capture_alloc(MPI_COMM_NULL,nk,nao,nb,nw,out);
}
int CRPA_CaptureAllocShared(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  return capture_alloc(comm,nk,nao,nb,nw,out);
}

static long long global_index(int i,int b,int p,int np)
{
  return ((long long)(i/b)*np+p)*b+i%b;
}

static int local_size(int n,int b,int p,int np)
{
  int full=n/b,tail=n%b;
  long long count=(long long)(full/np)*b;
  if(p<full%np)count+=b;
  else if(p==full%np)count+=tail;
  return (int)count;
}

static int valid(CRPA_LocalMatrix m,int nr,int nc)
{
  return m.mb>0&&m.nb>0&&m.nprow>0&&m.npcol>0&&
    m.prow>=0&&m.prow<m.nprow&&m.pcol>=0&&m.pcol<m.npcol&&
    m.rows==local_size(nr,m.mb,m.prow,m.nprow)&&
    m.cols==local_size(nc,m.nb,m.pcol,m.npcol)&&
    m.ld>=(m.rows>0?m.rows:1)&&
    (!m.rows||!m.cols||(m.data&&(size_t)m.ld<=SIZE_MAX/(size_t)m.cols/sizeof(*m.data)));
}

static int put(CRPA_LocalMatrix m,int nr,dcomplex *dest,int conjugate)
{
  int bad=0;
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int j=0;j<m.cols;j++){
    size_t gj=(size_t)global_index(j,m.nb,m.pcol,m.npcol);
    for(int i=0;i<m.rows;i++){
      size_t gi=(size_t)global_index(i,m.mb,m.prow,m.nprow);
      dcomplex z=m.data[i+(size_t)j*m.ld];
      if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      if(conjugate)z.i=-z.i;
      dest[gi+gj*nr]=z;
    }
  }
  return bad;
}

static int capture_k(CRPA_Capture *c,int ik,int leader,const double k[3],
                 const double *E,double weight,CRPA_LocalMatrix C,
                 CRPA_LocalMatrix A,CRPA_LocalMatrix U,int conjugate)
{
  int bad=0;
  if(!c||!c->state||c->finished||ik<0||ik>=c->nk||c->seen[ik]||
     (leader!=0&&leader!=1)||!isfinite(weight)||
     fabs(weight-1.0/c->nk)>1e-12||
     !valid(C,c->nao,c->nb)||!valid(A,c->nao,c->nw)||!valid(U,c->nb,c->nw))return 1;
  long long nrank=(long long)C.nprow*C.npcol;
  if(nrank>INT_MAX||nrank!=(long long)A.nprow*A.npcol||nrank!=(long long)U.nprow*U.npcol)return 1;
  if(leader){
    if(!E||!k)return 1;
    for(int j=0;j<3;j++)if(!isfinite(k[j]))return 1;
    for(int n=0;n<c->nb;n++)if(!isfinite(E[n])||(n&&E[n]<E[n-1]))return 1;
    memcpy(c->E+(size_t)ik*c->nb,E,(size_t)c->nb*sizeof(*E));
    memcpy(c->kcoord+(size_t)3*ik,k,3*sizeof(double));
    c->owners[ik]=1;c->expected[ik]=(int)nrank;
  }
  bad|=put(C,c->nao,c->C+(size_t)ik*c->nao*c->nb,conjugate);
  bad|=put(A,c->nao,c->A+(size_t)ik*c->nao*c->nw,conjugate);
  /* Hs is the actual polar factor C->A; sum |Hs|^2 over columns.
     This requires the same orthonormal KS subspace as EVs_PAO. */
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int i=0;i<U.rows;i++){
    size_t gi=(size_t)global_index(i,U.mb,U.prow,U.nprow);
    double x=0;
    for(int j=0;j<U.cols;j++){
      dcomplex z=U.data[i+(size_t)j*U.ld];
      x+=z.r*z.r+z.i*z.i;
    }
    if(!isfinite(x))bad=1;
    c->d[(size_t)ik*c->nb+gi]=x;
  }
  c->seen[ik]=1;return bad;
}

int CRPA_CaptureK(CRPA_Capture *c,int ik,int leader,const double k[3],
                 const double *E,double weight,CRPA_LocalMatrix C,
                 CRPA_LocalMatrix A,CRPA_LocalMatrix U)
{
  int bad=capture_k(c,ik,leader,k,E,weight,C,A,U,0);
  if(c&&bad)c->failed=1;
  return bad;
}

static int mesh_count(const int dims[3],int *nk)
{
  int n=1;
  if(!dims)return 1;
  for(int l=0;l<3;l++){
    if(dims[l]<=0||n>INT_MAX/dims[l])return 1;
    n*=dims[l];
  }
  *nk=n;return 0;
}

static int mesh_index(const int dims[3],const double origin[3],const double k[3],
                      int *idx,double canonical[3])
{
  int id=0;
  for(int l=0;l<3;l++){
    if(!isfinite(k[l])||!isfinite(origin[l]))return 1;
    double x=remainder(k[l]-origin[l],1.0)*dims[l],j=round(x);
    if(fabs(x-j)>1e-8)return 1;
    long long i=(long long)j%dims[l];if(i<0)i+=dims[l];
    id=id*dims[l]+(int)i;
    canonical[l]=origin[l]+(double)i/dims[l];
  }
  *idx=id;return 0;
}

int CRPA_CaptureMeshK(CRPA_Capture *c,const int dims[3],const double origin[3],
                 int leader,const double k[3],const double *E,int multiplicity,
                 CRPA_LocalMatrix C,CRPA_LocalMatrix A,CRPA_LocalMatrix U)
{
  int nk,ik,jk,bad=1;
  double km[3],kp[3],kn[3];
  if(!c||!origin||!k||mesh_count(dims,&nk)||nk!=c->nk||
     (multiplicity!=1&&multiplicity!=2))goto done;
  if(mesh_index(dims,origin,k,&ik,kp))goto done;
  if(multiplicity==2){
    for(int l=0;l<3;l++)km[l]=-k[l];
    if(mesh_index(dims,origin,km,&jk,kn)||jk==ik)goto done;
  }
  bad=capture_k(c,ik,leader,kp,E,1.0/nk,C,A,U,0);
  if(!bad&&multiplicity==2)bad=capture_k(c,jk,leader,kn,E,1.0/nk,C,A,U,1);
done:
  if(c&&bad)c->failed=1;
  return bad;
}

int CRPA_CaptureKQ(const int dims[3],const int qstep[3],int *map)
{
  int nk;
  if(!map||!qstep||mesh_count(dims,&nk))return 1;
  for(int k=0;k<nk;k++){
    int x[3]={k/dims[2]/dims[1],k/dims[2]%dims[1],k%dims[2]},id=0;
    for(int l=0;l<3;l++){
      long long j=((long long)x[l]+qstep[l])%dims[l];if(j<0)j+=dims[l];
      id=id*dims[l]+(int)j;
    }
    map[k]=id;
  }
  return 0;
}


static int sum_double(MPI_Comm comm,double *p,size_t n)
{
  int bad=0;
  while(n){
    int m=n>(size_t)(8*1024*1024)?8*1024*1024:(int)n;
    if(MPI_Allreduce(MPI_IN_PLACE,p,m,MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)bad=1;
    p+=m;n-=m;
  }
  return bad;
}

int CRPA_CaptureFinish(MPI_Comm comm,CRPA_Capture *c,double mu,double beta)
{
  int bad=!c||!c->state||c->failed||c->finished||!isfinite(mu)||!isfinite(beta)||beta<=0||!isfinite(1.0/beta)||1.0/beta<=0||
    sizeof(dcomplex)!=2*sizeof(double),all=0;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,c->owners,c->nk,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,c->seen,c->nk,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,c->expected,c->nk,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  for(int k=0;k<c->nk;k++)if(c->owners[k]!=1||c->seen[k]!=c->expected[k])return 1;
  /* Parent collective occurs only after the complete upstream k-loop. */
  if(c->shared){
    /* Publish disjoint local writes before one reduction per node. */
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    if(c->node_rank==0){
      bad|=sum_double(c->leaders,(double*)c->C,2*(size_t)c->nk*c->nao*c->nb);
      bad|=sum_double(c->leaders,(double*)c->A,2*(size_t)c->nk*c->nao*c->nw);
      mpi_require(comm,MPI_Win_sync(c->coeff_win));
    }
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
  }else{
    bad|=sum_double(comm,(double*)c->C,2*(size_t)c->nk*c->nao*c->nb);
    bad|=sum_double(comm,(double*)c->A,2*(size_t)c->nk*c->nao*c->nw);
  }
  bad|=sum_double(comm,c->E,(size_t)c->nk*c->nb);
  bad|=sum_double(comm,c->d,(size_t)c->nk*c->nb);
  bad|=sum_double(comm,c->kcoord,(size_t)c->nk*3);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  for(int k=0;k<c->nk;k++){
    memcpy(c->state[k].k,c->kcoord+(size_t)3*k,3*sizeof(double));
    for(int n=0;n<c->nb;n++){
      size_t i=(size_t)k*c->nb+n;
      double x=(c->E[i]-mu)*beta,t=exp(-fabs(x)),f=x>=0?t/(1+t):1/(1+t);
      c->f[i]=f;c->df[i]=-beta*t/((1+t)*(1+t));
      if(!isfinite(c->E[i])||!isfinite(c->d[i])||!isfinite(c->df[i])||
         c->d[i]<0||c->d[i]>1+1e-10)bad=1;
      else if(c->d[i]>1)c->d[i]=1;
    }
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  if(!all){c->kbt=1.0/beta;c->mu=mu;c->finished=1;}else c->failed=1;
  return all;
}
