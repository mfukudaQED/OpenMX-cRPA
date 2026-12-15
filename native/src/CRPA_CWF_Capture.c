#include "CRPA_CWF_Capture.h"
#include "CRPA_Dist_Internal.h"
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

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
  if(c->panels.target){
    MPI_Win_unlock_all(c->panels.win);
    MPI_Win_free(&c->panels.win);
    free(c->panels.target);
  }
  if(c->shared){
    MPI_Win_unlock_all(c->coeff_win);
    MPI_Win_free(&c->coeff_win);
    if(c->node_rank==0)MPI_Comm_free(&c->leaders);
    MPI_Comm_free(&c->node);
  }else{
    free(c->C);free(c->A);free(c->E);free(c->f);free(c->df);free(c->d);
  }
  CRPA_SpatialRelease(c->generated);
  free(c->state);free(c->d_local);free(c->kcoord);free(c->owners);free(c->seen);free(c->expected);memset(c,0,sizeof(*c));
}

/* Collective MPI failures are not recoverable inside the capture schedule. */
static void mpi_require(MPI_Comm comm,int status)
{
  if(status!=MPI_SUCCESS)MPI_Abort(comm,status);
}

/* Give each node leader a cyclic subset of panels. Every k is written
   exactly once, directly into its final window slot. */
static void panel_window(MPI_Comm comm,CRPA_Capture *c,int rank)
{
  CRPA_CoeffPanels *p=&c->panels;
  int nr,marker=c->node_rank==0?rank:-1,local=-1;
  void *base=NULL;
  mpi_require(comm,MPI_Comm_size(comm,&nr));
  mpi_require(comm,MPI_Allgather(&marker,1,MPI_INT,p->target,1,MPI_INT,comm));
  for(int i=0;i<nr;i++)if(p->target[i]>=0){
    if(i==rank)local=p->nowner;
    p->target[p->nowner++]=i;
  }
  if(p->nowner<=0)MPI_Abort(comm,1);
  int nlocal=local<0?0:c->nk/p->nowner+(local<c->nk%p->nowner);
  size_t panel_bytes=(size_t)c->nao*c->nb*sizeof(dcomplex);
  p->nk=c->nk;p->state=c->state;p->rank=rank;
  mpi_require(comm,MPI_Win_allocate((MPI_Aint)((size_t)nlocal*panel_bytes),
               1,MPI_INFO_NULL,comm,&base,&p->win));
  p->local_base=nlocal?base:NULL;
  mpi_require(comm,MPI_Win_lock_all(0,p->win));
  if(rank==0){
    int max_k=c->nk/p->nowner+(c->nk%p->nowner!=0);
    printf("[cRPA] Auxiliary KS panels: %d owner nodes, up to %d k panels / %.3f MiB per node\n",
           p->nowner,max_k,(double)max_k*panel_bytes/1048576.0);
    fflush(stdout);
  }
}

static int capture_alloc(MPI_Comm comm,int nk,int nao,int nb,int nw,int distributed,CRPA_Capture *out)
{
  CRPA_Capture c={0};
  int shared=comm!=MPI_COMM_NULL,bad=0,all=0,*targets=NULL;
  if(distributed&&!shared)return 1;
  size_t nc,na,total,nband,coeff_bytes=0,band_bytes=0,bytes_total=0;
  if(!out||nk<=0||nao<=0||nb<=0||nw<=0||nb>nao||nw>nb||
     !fits(nk,nao,nb,sizeof(dcomplex))||!fits(nk,nao,nw,sizeof(dcomplex))||
     !fits(nk,nb,1,sizeof(double))||!fits(nk,1,1,sizeof(CRPA_State))||!fits(nk,3,1,sizeof(double)))return 1;
  c.nk=nk;c.nao=nao;c.nb=nb;c.nw=nw;
  c.state=calloc((size_t)nk,sizeof(*c.state));
  nc=distributed?0:(size_t)nk*nao*nb;na=(size_t)nk*nao*nw;
  if(distributed){
    int nr;
    mpi_require(comm,MPI_Comm_size(comm,&nr));
    targets=malloc((size_t)nr*sizeof(*targets));
    bad=!targets||(size_t)nao*nb>INT_MAX/sizeof(dcomplex)||
        (size_t)nk*nao*nb>PTRDIFF_MAX/sizeof(dcomplex);
  }
  nband=(size_t)nk*nb;
  if(nc>SIZE_MAX-na||(nc+na)>PTRDIFF_MAX/sizeof(dcomplex)||
      nband>PTRDIFF_MAX/(4*sizeof(double)))bad=1;
  total=bad?0:nc+na;
  if(!bad){
    coeff_bytes=total*sizeof(dcomplex);
    band_bytes=nband*4*sizeof(double);
    if(band_bytes>PTRDIFF_MAX-coeff_bytes)bad=1;
    else bytes_total=coeff_bytes+band_bytes;
  }
  if(!shared&&!bad){
    c.C=calloc(nc,sizeof(*c.C));c.A=calloc(na,sizeof(*c.A));
    c.E=calloc(nband,sizeof(*c.E));c.d=calloc(nband,sizeof(*c.d));
    c.f=malloc(nband*sizeof(*c.f));c.df=malloc(nband*sizeof(*c.df));
  }
  if(shared&&!bad)c.d_local=calloc(nband,sizeof(*c.d_local));
  c.kcoord=calloc((size_t)nk*3,sizeof(*c.kcoord));
  c.owners=calloc((size_t)nk,sizeof(*c.owners));
  c.seen=calloc((size_t)nk,sizeof(*c.seen));
  c.expected=calloc((size_t)nk,sizeof(*c.expected));
  bad|=!c.state||(!shared&&(!c.C||!c.A||!c.E||!c.f||!c.df||!c.d))||
      (shared&&!c.d_local)||!c.kcoord||!c.owners||!c.seen||!c.expected;
  if(shared){
    mpi_require(comm,MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
    bad=all;
  }
  if(bad){free(targets);CRPA_CaptureFree(&c);return 1;}
  if(shared){
    int nr,unit,rank;
    MPI_Aint bytes=(MPI_Aint)bytes_total,got=0;
    void *base=NULL;
    mpi_require(comm,MPI_Comm_rank(comm,&rank));
    mpi_require(comm,MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&c.node));
    mpi_require(comm,MPI_Comm_rank(c.node,&c.node_rank));
    mpi_require(comm,MPI_Comm_size(c.node,&nr));
    mpi_require(comm,MPI_Comm_split(comm,c.node_rank==0?0:MPI_UNDEFINED,rank,&c.leaders));
    mpi_require(comm,MPI_Win_allocate_shared(c.node_rank==0?bytes:0,1,MPI_INFO_NULL,c.node,&base,&c.coeff_win));
    mpi_require(comm,MPI_Win_shared_query(c.coeff_win,0,&got,&unit,&base));
    if(!base||got<bytes)MPI_Abort(comm,1);
    c.shared=1;c.C=distributed?NULL:(dcomplex*)base;c.A=(dcomplex*)base+nc;
    if(distributed){
      c.panels.target=targets;
      panel_window(comm,&c,rank);
    }
    c.E=(double*)((unsigned char*)base+coeff_bytes);
    c.d=c.E+nband;c.f=c.d+nband;c.df=c.f+nband;
    mpi_require(comm,MPI_Win_lock_all(0,c.coeff_win));
    /* Initialize E for node-leader reduction; the other scalars first
       touch their shared storage after rank-local capture completes. */
    size_t lo=(total/nr)*c.node_rank+(size_t)(c.node_rank<total%nr?c.node_rank:total%nr);
    size_t count=total/nr+(c.node_rank<total%nr);
    memset((dcomplex*)base+lo,0,count*sizeof(dcomplex));
    size_t blo=(nband/nr)*c.node_rank+(size_t)(c.node_rank<nband%nr?c.node_rank:nband%nr);
    size_t bcount=nband/nr+(c.node_rank<nband%nr);
    memset(c.E+blo,0,bcount*sizeof(*c.E));
    if(rank==0){
      printf("[cRPA] Capture storage: nk=%d nao=%d nb=%d nw=%d, per-node coefficient %.3f MiB, shared band scalars %.3f MiB, temporary projector weights %.3f MiB/rank\n",
             nk,nao,nb,nw,(double)coeff_bytes/1048576.0,(double)band_bytes/1048576.0,
             (double)nband*sizeof(double)/1048576.0);
      fflush(stdout);
    }
    mpi_require(comm,MPI_Win_sync(c.coeff_win));
    mpi_require(comm,MPI_Barrier(c.node));
    mpi_require(comm,MPI_Win_sync(c.coeff_win));
  }
  for(int k=0;k<nk;k++){
    CRPA_State *s=c.state+k;
    s->nao=nao;s->nb=nb;s->nw=nw;s->weight=1.0/nk;
    if(c.C)s->C=c.C+(size_t)k*nao*nb;
    s->A=c.A+(size_t)k*nao*nw;
    s->E=c.E+(size_t)k*nb;s->f=c.f+(size_t)k*nb;
    s->df=c.df+(size_t)k*nb;s->d=c.d+(size_t)k*nb;
  }
  *out=c;return 0;
}

int CRPA_CaptureAlloc(int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  return capture_alloc(MPI_COMM_NULL,nk,nao,nb,nw,0,out);
}
int CRPA_CaptureAllocShared(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  return capture_alloc(comm,nk,nao,nb,nw,0,out);
}
int CRPA_CaptureAllocSpinorShared(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  if(nao<=0||nao>INT_MAX/2)return 1;
  if(capture_alloc(comm,nk,2*nao,nb,nw,0,out))return 1;
  for(int k=0;k<nk;k++){
    out->state[k].nao=nao;out->state[k].nspinor=2;
  }
  return 0;
}
int CRPA_CaptureAllocCollinearShared(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  int bad=nk<=0||nk>INT_MAX/2||nb<=0||nb>INT_MAX/2||nw<=0||nw>INT_MAX/2,all=0;
  mpi_require(comm,MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
  if(all||CRPA_CaptureAllocSpinorShared(comm,nk,nao,2*nb,2*nw,out))return 1;
  int *owners=calloc((size_t)2*nk,sizeof(int)),*seen=calloc((size_t)2*nk,sizeof(int)),
      *expected=calloc((size_t)2*nk,sizeof(int));
  bad=!owners||!seen||!expected;
  mpi_require(comm,MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
  if(all){free(owners);free(seen);free(expected);CRPA_CaptureFree(out);return 1;}
  free(out->owners);free(out->seen);free(out->expected);
  out->owners=owners;out->seen=seen;out->expected=expected;out->collinear=1;
  for(int k=0;k<nk;k++)out->state[k].collinear=1;
  return 0;
}
int CRPA_CaptureAllocPanels(MPI_Comm comm,int nk,int nao,int nb,int nw,CRPA_Capture *out)
{
  return capture_alloc(comm,nk,nao,nb,nw,1,out);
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
                 CRPA_LocalMatrix A,CRPA_LocalMatrix U,int conjugate,int spin)
{
  int bad=0;
  if(!c||!c->state||c->finished||ik<0||ik>=c->nk||
     (c->collinear?(spin<0||spin>1):spin!=-1))return 1;
  int cl=c->collinear,ns=cl?2:1,na=c->nao/ns,nb=c->nb/ns,nw=c->nw/ns;
  int source_nw=c->nw_full?c->nw_full/ns:nw;
  int slot=ik+(cl?spin*c->nk:0);
  if(c->seen[slot]||
     (leader!=0&&leader!=1)||!isfinite(weight)||
     fabs(weight-1.0/c->nk)>1e-12||
     !valid(C,na,nb)||!valid(A,na,source_nw)||!valid(U,nb,source_nw))return 1;
  long long nrank=(long long)C.nprow*C.npcol;
  if(nrank>INT_MAX||nrank!=(long long)A.nprow*A.npcol||nrank!=(long long)U.nprow*U.npcol)return 1;
  if(leader){
    if(!E||!k)return 1;
    for(int j=0;j<3;j++)if(!isfinite(k[j]))return 1;
    for(int n=0;n<nb;n++)if(!isfinite(E[n])||(n&&E[n]<E[n-1]))return 1;
    memcpy(c->E+(size_t)ik*c->nb+(cl?spin*nb:0),E,(size_t)nb*sizeof(*E));
    if(!cl||spin==0)memcpy(c->kcoord+(size_t)3*ik,k,3*sizeof(double));
    c->owners[slot]=1;c->expected[slot]=(int)nrank;
  }
  if(c->panels.target){
    const CRPA_CoeffPanels *p=&c->panels;
    if(!leader||nrank!=1||conjugate||C.rows!=c->nao||C.cols!=c->nb||C.ld!=c->nao)return 1;
    int target=p->target[ik%p->nowner];
    size_t n=(size_t)c->nao*c->nb;
    for(size_t j=0;j<n;j++)if(!isfinite(C.data[j].r)||!isfinite(C.data[j].i))return 1;
    int bytes=(int)(n*sizeof(dcomplex));
    MPI_Aint off=(MPI_Aint)(ik/p->nowner)*bytes;
    if(MPI_Put(C.data,bytes,MPI_BYTE,target,off,bytes,MPI_BYTE,p->win)!=MPI_SUCCESS||
       MPI_Win_flush_local(target,p->win)!=MPI_SUCCESS)return 1;
  }else if(cl){
    /* Embed the two independently solved scalar channels in disjoint
       spin rows. KS columns are spin-major; guide columns interleave spin. */
    dcomplex *cd=c->C+(size_t)ik*c->nao*c->nb;
    dcomplex *ad=c->A+(size_t)ik*c->nao*c->nw;
    for(int j=0;j<C.cols;j++)for(int i=0;i<C.rows;i++){
      size_t gi=(size_t)global_index(i,C.mb,C.prow,C.nprow)+spin*na;
      size_t gj=(size_t)global_index(j,C.nb,C.pcol,C.npcol)+spin*nb;
      dcomplex z=C.data[i+(size_t)j*C.ld];
      if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      if(conjugate)z.i=-z.i;
      cd[gi+gj*c->nao]=z;
    }
    for(int j=0;j<A.cols;j++){
      int gj=2*global_index(j,A.nb,A.pcol,A.npcol)+spin;
      if(c->full_to_target)gj=c->full_to_target[gj];
      if(gj<0)continue;
      for(int i=0;i<A.rows;i++){
        size_t gi=(size_t)global_index(i,A.mb,A.prow,A.nprow)+spin*na;
        dcomplex z=A.data[i+(size_t)j*A.ld];
        if(!isfinite(z.r)||!isfinite(z.i))bad=1;
        if(conjugate)z.i=-z.i;
        ad[gi+(size_t)gj*c->nao]=z;
      }
    }
  }else{
    bad|=put(C,c->nao,c->C+(size_t)ik*c->nao*c->nb,conjugate);
    if(!c->full_to_target)bad|=put(A,c->nao,c->A+(size_t)ik*c->nao*c->nw,conjugate);
    else{
      dcomplex *ad=c->A+(size_t)ik*c->nao*c->nw;
      for(int j=0;j<A.cols;j++){
        int gj=c->full_to_target[global_index(j,A.nb,A.pcol,A.npcol)];
        if(gj<0)continue;
        for(int i=0;i<A.rows;i++){
          size_t gi=(size_t)global_index(i,A.mb,A.prow,A.nprow);
          dcomplex z=A.data[i+(size_t)j*A.ld];
          if(!isfinite(z.r)||!isfinite(z.i))bad=1;
          if(conjugate)z.i=-z.i;
          ad[gi+(size_t)gj*c->nao]=z;
        }
      }
    }
  }
  /* Hs is the actual polar factor C->A; sum |Hs|^2 over columns.
     This requires the same orthonormal KS subspace as EVs_PAO. */
  double *part=c->shared?c->d_local:c->d;
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int i=0;i<U.rows;i++){
    size_t gi=(size_t)global_index(i,U.mb,U.prow,U.nprow);
    double x=0;
    for(int j=0;j<U.cols;j++){
      if(c->full_to_target){
        int gj=global_index(j,U.nb,U.pcol,U.npcol);
        if(cl)gj=2*gj+spin;
        if(c->full_to_target[gj]<0)continue;
      }
      dcomplex z=U.data[i+(size_t)j*U.ld];
      x+=z.r*z.r+z.i*z.i;
    }
    if(!isfinite(x))bad=1;
    part[(size_t)ik*c->nb+gi+(cl?spin*nb:0)]=x;
  }
  c->seen[slot]=1;return bad;
}

int CRPA_CaptureK(CRPA_Capture *c,int ik,int leader,const double k[3],
                 const double *E,double weight,CRPA_LocalMatrix C,
                 CRPA_LocalMatrix A,CRPA_LocalMatrix U)
{
  int bad=capture_k(c,ik,leader,k,E,weight,C,A,U,0,-1);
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
     (multiplicity!=1&&multiplicity!=2)||
     (c->state&&c->state[0].nspinor&&multiplicity!=1))goto done;
  if(mesh_index(dims,origin,k,&ik,kp))goto done;
  if(multiplicity==2){
    for(int l=0;l<3;l++)km[l]=-k[l];
    if(mesh_index(dims,origin,km,&jk,kn)||jk==ik)goto done;
  }
  bad=capture_k(c,ik,leader,kp,E,1.0/nk,C,A,U,0,-1);
  if(!bad&&multiplicity==2)bad=capture_k(c,jk,leader,kn,E,1.0/nk,C,A,U,1,-1);
done:
  if(c&&bad)c->failed=1;
  return bad;
}

int CRPA_CaptureCollinearMeshK(CRPA_Capture *c,const int dims[3],const double origin[3],
                 int spin,int leader,const double k[3],const double *E,int multiplicity,
                 CRPA_LocalMatrix C,CRPA_LocalMatrix A,CRPA_LocalMatrix U)
{
  int nk,ik,jk,bad=1;
  double km[3],kp[3],kn[3];
  if(!c||!c->collinear||spin<0||spin>1||!origin||!k||
     mesh_count(dims,&nk)||nk!=c->nk||(multiplicity!=1&&multiplicity!=2))goto done;
  if(mesh_index(dims,origin,k,&ik,kp))goto done;
  if(multiplicity==2){
    for(int l=0;l<3;l++)km[l]=-k[l];
    if(mesh_index(dims,origin,km,&jk,kn)||jk==ik)goto done;
  }
  bad=capture_k(c,ik,leader,kp,E,1.0/nk,C,A,U,0,spin);
  if(!bad&&multiplicity==2)bad=capture_k(c,jk,leader,kn,E,1.0/nk,C,A,U,1,spin);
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

/* Process columns are summed locally, without concurrent process writes
   to the same shared element. The node leader owns the receive buffer. */
static void node_projector_sum(MPI_Comm comm,CRPA_Capture *c)
{
  size_t n=(size_t)c->nk*c->nb,off=0;
  while(off<n){
    int m=n-off>(size_t)(8*1024*1024)?8*1024*1024:(int)(n-off);
    mpi_require(comm,MPI_Reduce(c->d_local+off,c->node_rank==0?c->d+off:NULL,
                               m,MPI_DOUBLE,MPI_SUM,0,c->node));
    off+=(size_t)m;
  }
  free(c->d_local);c->d_local=NULL;
}

int CRPA_CaptureFinish(MPI_Comm comm,CRPA_Capture *c,double mu,double beta)
{
  int bad=!c||!c->state||c->failed||c->finished||!isfinite(mu)||!isfinite(beta)||beta<=0||!isfinite(1.0/beta)||1.0/beta<=0||
    sizeof(dcomplex)!=2*sizeof(double),all=0;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  int slots=c->nk*(c->collinear?2:1);
  if(MPI_Allreduce(MPI_IN_PLACE,c->owners,slots,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,c->seen,slots,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  if(MPI_Allreduce(MPI_IN_PLACE,c->expected,slots,MPI_INT,MPI_SUM,comm)!=MPI_SUCCESS)return 1;
  for(int k=0;k<slots;k++)if(c->owners[k]!=1||c->seen[k]!=c->expected[k])return 1;
  /* Publish all RMA writes before response can start on any q group. */
  if(c->panels.target)mpi_require(comm,MPI_Win_flush_all(c->panels.win));
  /* Parent collective occurs only after the complete upstream k-loop. */
  if(c->shared){
    node_projector_sum(comm,c);
    /* Publish disjoint local writes before one reduction per node. */
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    if(c->node_rank==0){
      if(c->C)bad|=sum_double(c->leaders,(double*)c->C,2*(size_t)c->nk*c->nao*c->nb);
      bad|=sum_double(c->leaders,(double*)c->A,2*(size_t)c->nk*c->nao*c->nw);
      bad|=sum_double(c->leaders,c->E,(size_t)c->nk*c->nb);
      bad|=sum_double(c->leaders,c->d,(size_t)c->nk*c->nb);
      mpi_require(comm,MPI_Win_sync(c->coeff_win));
    }
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
  }else{
    bad|=sum_double(comm,(double*)c->C,2*(size_t)c->nk*c->nao*c->nb);
    bad|=sum_double(comm,(double*)c->A,2*(size_t)c->nk*c->nao*c->nw);
    bad|=sum_double(comm,c->E,(size_t)c->nk*c->nb);
    bad|=sum_double(comm,c->d,(size_t)c->nk*c->nb);
  }
  bad|=sum_double(comm,c->kcoord,(size_t)c->nk*3);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  /* All ranks have completed their RMA writes before the parent reduction.
     Synchronize the owner's private copy before any subsequent local load. */
  if(c->panels.local_base)mpi_require(comm,MPI_Win_sync(c->panels.win));
  for(int k=0;k<c->nk;k++)
    memcpy(c->state[k].k,c->kcoord+(size_t)3*k,3*sizeof(double));
  int nr=1,r=0;
  if(c->shared){mpi_require(comm,MPI_Comm_size(c->node,&nr));r=c->node_rank;}
  int extra=c->nk%nr,klo=(c->nk/nr)*r+(r<extra?r:extra);
  int klen=c->nk/nr+(r<extra);
  for(int k=klo;k<klo+klen;k++){
    for(int n=0;n<c->nb;n++){
      size_t i=(size_t)k*c->nb+n;
      double x=(c->E[i]-mu)*beta,t=exp(-fabs(x)),f=x>=0?t/(1+t):1/(1+t);
      c->f[i]=f;c->df[i]=-beta*t/((1+t)*(1+t));
      if(!isfinite(c->E[i])||!isfinite(c->d[i])||!isfinite(c->df[i])||
         c->d[i]<0||c->d[i]>1+1e-10)bad=1;
      else if(c->d[i]>1)c->d[i]=1;
    }
  }
  if(c->shared){
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  if(!all){c->kbt=1.0/beta;c->mu=mu;c->finished=1;}else c->failed=1;
  return all;
}

/* Complete S-orthonormal KS basis: C^{-1}=C^H S. Each node updates
   disjoint k slices in the existing shared storage, not new mesh copies. */
#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zgesv,ZGESV)(int*,int*,dcomplex*,int*,int*,dcomplex*,int*,int*);
extern void F77_NAME(zheev,ZHEEV)(char*,char*,int*,dcomplex*,int*,double*,dcomplex*,int*,double*,int*);
static int spinor_block_end(const CRPA_State *s,int start)
{
  int end=start+1,limit=s->collinear&&start<s->nb/2?s->nb/2:s->nb;
  double e=s->E[start],tol=64*DBL_EPSILON*fmax(1.0,fabs(e));
  while(end<limit&&fabs(s->E[end]-e)<=tol)end++;
  return end;
}

static int capture_target_gauge(MPI_Comm comm,CRPA_Capture *c,int legacy)
{
  int rank,nr=1,r=0,bad=0,all=0,blocks=0,total=0;
  MPI_Comm_rank(comm,&rank);
  if(!c||!c->finished||!c->state)return 1;
  if(c->nb!=c->nao)return 0;
  if(!c->C||!c->A||c->panels.target)return 1;
  if(c->shared){mpi_require(comm,MPI_Comm_size(c->node,&nr));r=c->node_rank;}
  int n=c->nb,nw=c->nw;
  for(int k=r;k<c->nk&&!bad;k+=nr){
    CRPA_State *s=c->state+k;
    int have=0;
    for(int i=0;i<n;){int j=spinor_block_end(s,i);if(j-i>1)have=1;i=j;}
    if(!have)continue;
    if(!fits(n,n,1,sizeof(dcomplex))||!fits(n,nw,1,sizeof(dcomplex))){bad=1;break;}
    dcomplex *lu=malloc((size_t)n*n*sizeof(*lu)),*Q=malloc((size_t)n*nw*sizeof(*Q));
    int *ip=malloc((size_t)n*sizeof(*ip)),info=0;
    bad=!lu||!Q||!ip;
    if(!bad){
      memcpy(lu,s->C,(size_t)n*n*sizeof(*lu));
      memcpy(Q,s->A,(size_t)n*nw*sizeof(*Q));
      F77_NAME(zgesv,ZGESV)(&n,&nw,lu,&n,ip,Q,&n,&info);
      bad=info!=0;
    }
    for(int i=0;i<n&&!bad;i++){
      double d=0;
      for(int j=0;j<nw;j++){dcomplex z=Q[i+(size_t)j*n];d+=z.r*z.r+z.i*z.i;}
      if(!isfinite(d)||fabs(d-s->d[i])>1e-8)bad=1;
    }
    dcomplex *C=c->C+(size_t)k*n*n;
    double *E=c->E+(size_t)k*n,*f=c->f+(size_t)k*n,*df=c->df+(size_t)k*n,*d=c->d+(size_t)k*n;
    for(int first=0;first<n&&!bad;){
      int end=spinor_block_end(s,first),m=end-first;
      if(m>1){
        int lw=2*m-1;char job='V',uplo='U';
        dcomplex *G=malloc((size_t)m*m*sizeof(*G)),*w=malloc((size_t)lw*sizeof(*w));
        double *ev=malloc((size_t)m*sizeof(*ev)),*rw=malloc((size_t)(3*m-2)*sizeof(*rw));
        bad=!G||!w||!ev||!rw;
        if(!bad){
          for(int j=0;j<m;j++)for(int i=0;i<m;i++){
            dcomplex z={0,0};
            for(int a=0;a<nw;a++){
              dcomplex x=Q[first+i+(size_t)a*n],y=Q[first+j+(size_t)a*n];
              z.r+=x.r*y.r+x.i*y.i;z.i+=x.i*y.r-x.r*y.i;
            }
            G[i+(size_t)j*m]=z;
          }
          F77_NAME(zheev,ZHEEV)(&job,&uplo,&m,G,&m,ev,w,&lw,rw,&info);
          bad=info!=0;
          double e=0;
          for(int j=first;j<end;j++)e+=E[j]/m;
          double beta=1.0/c->kbt,t=exp(-fabs((e-c->mu)*beta));
          for(int j=0;j<m&&!bad;j++){
            if(!isfinite(ev[j])||ev[j]<-1e-8||ev[j]>1+1e-8){bad=1;break;}
            for(int i=0;i<n;i++){
              dcomplex z={0,0};
              for(int h=0;h<m;h++){
                dcomplex x=C[i+(size_t)(first+h)*n],y=G[h+(size_t)j*m];
                z.r+=x.r*y.r-x.i*y.i;z.i+=x.r*y.i+x.i*y.r;
              }
              lu[i+(size_t)j*n]=z;
            }
            E[first+j]=e;f[first+j]=e>=c->mu?t/(1+t):1/(1+t);
            df[first+j]=-beta*t/((1+t)*(1+t));d[first+j]=fmax(0,fmin(1,ev[j]));
          }
          if(!bad){memcpy(C+(size_t)first*n,lu,(size_t)n*m*sizeof(*C));blocks++;}
        }
        free(G);free(w);free(ev);free(rw);
      }
      first=end;
    }
    free(lu);free(Q);free(ip);
  }
  if(c->shared){
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  if(c->shared)mpi_require(comm,MPI_Reduce(&blocks,&total,1,MPI_INT,MPI_SUM,0,c->node));
  else total=blocks;
  if(rank==0)printf("[cRPA] %s target gauge: %d roundoff-degenerate blocks on root node\n",legacy?"Periodic spinor":"Selected",total);
  return 0;
}

int CRPA_CaptureSpinorGauge(MPI_Comm comm,CRPA_Capture *c)
{
  if(!c||!c->state||c->state[0].nspinor!=2)return 1;
  return capture_target_gauge(comm,c,1);
}

int CRPA_CaptureTargetGauge(MPI_Comm comm,CRPA_Capture *c)
{
  return capture_target_gauge(comm,c,0);
}

int CRPA_CaptureTargetWindow(MPI_Comm comm,CRPA_Capture *c,double emin,double emax)
{
  int bad=!c||!c->finished||!isfinite(emin)||!isfinite(emax)||emin>=emax,all=0;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  int nr=1,r=0;
  if(c->shared){mpi_require(comm,MPI_Comm_size(c->node,&nr));r=c->node_rank;}
  double trace[2]={0,0},sum[2]={0,0};
  /* Apply the mask only after the final degenerate-basis rotation. */
  for(int k=r;k<c->nk;k+=nr)for(int n=0;n<c->nb;n++){
    size_t i=(size_t)k*c->nb+n;
    double e=c->E[i]-c->mu;
    trace[0]+=c->d[i];
    if(e<emin||e>emax)c->d[i]=0;
    trace[1]+=c->d[i];
  }
  if(c->shared){
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Barrier(c->node));
    mpi_require(comm,MPI_Win_sync(c->coeff_win));
    mpi_require(comm,MPI_Reduce(trace,sum,2,MPI_DOUBLE,MPI_SUM,0,c->node));
  }else memcpy(sum,trace,sizeof(sum));
  int rank;MPI_Comm_rank(comm,&rank);
  if(rank==0)printf("[cRPA] Target window: nk=%d mean trace before=%.12g after=%.12g\n",
    c->nk,sum[0]/c->nk,sum[1]/c->nk);
  return 0;
}
