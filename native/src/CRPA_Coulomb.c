#include "CRPA_Dist_Internal.h"
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zherk,ZHERK)(char*,char*,int*,int*,double*,const dcomplex*,int*,double*,dcomplex*,int*);

/* Upper triangle update from a bounded tile of conjugate local form factors. */
static void add_long(int np,int n,const dcomplex *F,dcomplex *v)
{
  char upper='U',normal='N';double one=1.0;
  F77_NAME(zherk,ZHERK)(&upper,&normal,&np,&n,&one,F,&np,&one,v,&np);
}

/* Reference finite-q Ewald integration. Near singularity is integrated
   in spherical coordinates around the left quadrature point: r^2/r=r.
   The outer quadrature lies on the smaller PAO support sphere.
   This deliberately keeps all local integration errors controllable
   by quadrature orders; a fast ERI backend can replace the short term. */
typedef struct { double xyz[3],charge; } CRPA_Sample;
typedef struct { double *r,*wr,*u,*wu,*cp,*sp; int nr,nu,nphi; } CRPA_Grid;

static double dot(const double *a,const double *b)
{
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static void cross(const double *a,const double *b,double *c)
{
  c[0]=a[1]*b[2]-a[2]*b[1];
  c[1]=a[2]*b[0]-a[0]*b[2];
  c[2]=a[0]*b[1]-a[1]*b[0];
}
static double norm(const double *a){return sqrt(dot(a,a));}

static int gauss(int n,double *x,double *w)
{
  double pi=acos(-1.0);
  for(int i=0;i<(n+1)/2;i++){
    double z=cos(pi*(i+0.75)/(n+0.5)),dp=0;
    int converged=0;
    for(int it=0;it<100;it++){
      double p=1,prev=0;
      for(int j=1;j<=n;j++){
        double tmp=prev;prev=p;p=((2.0*j-1)*z*prev-(j-1.0)*tmp)/j;
      }
      dp=n*(z*p-prev)/(z*z-1);
      double dz=p/dp;
      if(fabs(dz)<4e-15){converged=1;break;}
      z-=dz;
    }
    if(!converged||!isfinite(dp)||dp==0)return 1;
    x[i]=-z;x[n-1-i]=z;w[i]=w[n-1-i]=2/((1-z*z)*dp*dp);
  }
  return 0;
}

static double density(const CRPA_Pair *p,const CRPA_AO *ao,
                       const double x[3],CRPA_Orbital orbital,void *ctx)
{
  double r[3],s[3];
  for(int l=0;l<3;l++){
    r[l]=x[l]-ao[p->mu].tau[l];
    s[l]=x[l]-ao[p->nu].tau[l]-p->shift[l];
  }
  if(dot(r,r)>ao[p->mu].rc*ao[p->mu].rc||
     dot(s,s)>ao[p->nu].rc*ao[p->nu].rc)return 0;
  return orbital(ctx,p->mu,r)*orbital(ctx,p->nu,s);
}

static int sample(const CRPA_Pair *p,const CRPA_AO *ao,const CRPA_Grid *g,
                  CRPA_Orbital orbital,void *ctx,CRPA_Sample *out)
{
  double pi2=2*acos(-1.0);
  size_t k=0;
  for(int i=0;i<g->nr;i++){
    double r=0.5*p->radius*(1+g->r[i]),wr=0.5*p->radius*g->wr[i]*r*r;
    for(int j=0;j<g->nu;j++){
      double u=g->u[j],s=sqrt(fmax(0,1-u*u));
      for(int m=0;m<g->nphi;m++,k++){
        CRPA_Sample *t=out+k;
        t->xyz[0]=p->center[0]+r*s*g->cp[m];
        t->xyz[1]=p->center[1]+r*s*g->sp[m];
        t->xyz[2]=p->center[2]+r*u;
        t->charge=wr*g->wu[j]*pi2/g->nphi*density(p,ao,t->xyz,orbital,ctx);
        if(!isfinite(t->charge))return 1;
      }
    }
  }
  return 0;
}

/* Integrate b_J(r') erfc(eta |x-r'-T|)/|x-r'-T| over its support.
   Restrict solid angle to rays intersecting the enclosing sphere. */
static double short_potential(const double x[3],const double T[3],
                  const CRPA_Pair *p,const CRPA_AO *ao,const CRPA_Grid *g,
                  CRPA_Orbital orbital,void *ctx,double eta)
{
  double axis[3],e1[3],e2[3],seed[3]={0,0,0},D[3],d,R=p->radius,sum=0;
  double pi2=2*acos(-1.0),umin=-1;
  for(int l=0;l<3;l++)D[l]=p->center[l]+T[l]-x[l];
  d=norm(D);
  if(d==0){axis[0]=0;axis[1]=0;axis[2]=1;}
  else for(int l=0;l<3;l++)axis[l]=D[l]/d;
  seed[fabs(axis[0])<0.8?0:1]=1;
  cross(axis,seed,e1);
  double n=norm(e1);
  for(int l=0;l<3;l++)e1[l]/=n;
  cross(axis,e1,e2);
  if(d>=R)umin=sqrt(fmax(0,1-(R/d)*(R/d)));
  for(int j=0;j<g->nu;j++){
    double u=umin+0.5*(1-umin)*(1+g->u[j]);
    double st=sqrt(fmax(0,1-u*u));
    double h2=R*R-d*d*(1-u*u);
    if(h2<=0)continue;
    double h=sqrt(h2),lo=fmax(0,d*u-h),hi=d*u+h;
    if(hi<=lo)continue;
    double half=0.5*(hi-lo),mid=0.5*(hi+lo);
    double w=0.5*(1-umin)*g->wu[j]*pi2/g->nphi;
    /* Radius and kernel are independent of azimuth. */
    for(int i=0;i<g->nr;i++){
      double rr=mid+half*g->r[i],rad=w*half*g->wr[i]*rr*erfc(eta*rr);
      double center[3],scale=rr*st;
      for(int l=0;l<3;l++)center[l]=x[l]+rr*u*axis[l]-T[l];
      for(int m=0;m<g->nphi;m++){
        double y[3];
        for(int l=0;l<3;l++)y[l]=center[l]+scale*(g->cp[m]*e1[l]+g->sp[m]*e2[l]);
        sum+=rad*density(p,ao,y,orbital,ctx);
      }
    }
  }
  return sum;
}

static int integer_bounds(double x,double r,int *lo,int *hi)
{
  double l=ceil(x-r-1e-10),h=floor(x+r+1e-10);
  if(!isfinite(l)||!isfinite(h)||l<INT_MIN+1.0||h>INT_MAX-1.0)return 1;
  *lo=(int)l;*hi=(int)h;return 0;
}

typedef struct {int T[3];double v;} CRPA_SRRecord;
typedef struct {CRPA_SRRecord *rec;size_t n,cap;int ready,overflow;} CRPA_SRPair;
struct CRPA_CoulombCache {
  int rank,nr,np,block;
  size_t nentry,limit;
  CRPA_SRPair *entry;
  int *keys;
  size_t form_budget;
  CRPA_ColumnContext *column;
};

/* The distributed path indexes records by local matrix offset. */
CRPA_CoulombCache *CRPA_CacheCreateDist(int rank,int nr,int np,int block,size_t bytes)
{
  int pr,pc,m,n;
  size_t count;
  CRPA_CoulombCache *c;
  if(rank<0||nr<=0||rank>=nr||np<=0||block<=0||bytes<=sizeof(*c))return NULL;
  bytes-=sizeof(*c);if(block>np)block=np;
  CRPA_GridShape(nr,&pr,&pc);
  m=CRPA_LocalSize(np,block,rank/pc,pr);
  n=CRPA_LocalSize(np,block,rank%pc,pc);
  if(!m||!n||(size_t)m>SIZE_MAX/(size_t)n)return NULL;
  count=(size_t)m*n;
  if(count>bytes/sizeof(CRPA_SRPair))return NULL;
  c=calloc(1,sizeof(*c));if(!c)return NULL;
  c->rank=rank;c->nr=nr;c->np=np;c->block=block;c->nentry=count;
  c->limit=(bytes-count*sizeof(CRPA_SRPair))/count/sizeof(CRPA_SRRecord);
  if(!c->limit){free(c);return NULL;}
  c->entry=calloc(count,sizeof(*c->entry));
  if(!c->entry){free(c);return NULL;}
  return c;
}

/* Explicit per-rank memory budget; over-budget pairs use direct quadrature. */
CRPA_CoulombCache *CRPA_CacheCreate(int rank,int nr,int np,size_t bytes)
{
  size_t n=0;
  CRPA_CoulombCache *c;
  if(rank<0||nr<=0||rank>=nr||np<=0||bytes<=sizeof(*c))return NULL;
  bytes-=sizeof(*c);
  for(long long j=rank;j<np;j+=nr){
    if(n>SIZE_MAX-(size_t)(j+1))return NULL;
    n+=(size_t)(j+1);
  }
  if(!n||n>bytes/sizeof(CRPA_SRPair))return NULL;
  c=calloc(1,sizeof(*c));if(!c)return NULL;
  c->rank=rank;c->nr=nr;c->np=np;c->nentry=n;
  c->limit=(bytes-n*sizeof(CRPA_SRPair))/n/sizeof(CRPA_SRRecord);
  if(!c->limit){free(c);return NULL;}
  c->entry=calloc(n,sizeof(*c->entry));
  if(!c->entry){free(c);return NULL;}
  return c;
}

void CRPA_CacheFree(CRPA_CoulombCache *c)
{
  if(!c)return;
  for(size_t i=0;i<c->nentry;i++)free(c->entry[i].rec);
  CRPA_ColumnClose(c->column);free(c->keys);free(c->entry);free(c);
}

/* Four bounded slots per cyclic row: diagonal and three hashed pivots.
   A miss/overflow never changes the integral. Each row has one writer. */
CRPA_CoulombCache *CRPA_CacheCreateColumn(int rank,int nr,int np,size_t bytes)
{
  if(rank<0||rank>=nr||nr<=0||np<=0)return NULL;
  CRPA_CoulombCache *c=calloc(1,sizeof(*c));
  if(!c)return NULL;
  c->rank=rank;c->nr=nr;c->np=np;c->block=-1;
  size_t m=(size_t)CRPA_LocalSize(np,1,rank,nr),n=4*m;
  c->form_budget=bytes/2;
  bytes-=c->form_budget;
  if(n&&n<=bytes/(sizeof(CRPA_SRPair)+sizeof(int))){
    size_t left=bytes-n*(sizeof(CRPA_SRPair)+sizeof(int));
    c->limit=left/n/sizeof(CRPA_SRRecord);
    if(c->limit){
      c->entry=calloc(n,sizeof(*c->entry));c->keys=malloc(n*sizeof(*c->keys));
      if(c->entry&&c->keys){c->nentry=n;for(size_t i=0;i<n;i++)c->keys[i]=-1;}
      else {free(c->entry);free(c->keys);c->entry=NULL;c->keys=NULL;}
    }
  }
  return c;
}
static CRPA_SRPair *column_entry(CRPA_CoulombCache *c,int row,int ip,int jp)
{
  if(!c||!c->keys)return NULL;
  size_t ix=4*(size_t)row+(ip==jp?0:1+(size_t)jp%3);
  CRPA_SRPair *e=c->entry+ix;
  if(c->keys[ix]!=jp){
    free(e->rec);memset(e,0,sizeof(*e));c->keys[ix]=jp;
  }
  return e;
}

static CRPA_SRPair *cache_entry(CRPA_CoulombCache *c,int i,int j)
{
  if(!c)return NULL;
  size_t m=(size_t)(j/c->nr),off=0;
  if(m)off=m*((size_t)c->rank+1)+(m*(m-1)/2)*(size_t)c->nr;
  return c->entry+off+(size_t)i;
}

static void cache_append(CRPA_SRPair *e,size_t limit,int i,int j,int k,double v)
{
  if(!e||e->overflow)return;
  if(e->n==limit){free(e->rec);e->rec=NULL;e->n=e->cap=0;e->overflow=1;return;}
  if(e->n==e->cap){
    size_t cap=e->cap?(e->cap>limit/2?limit:2*e->cap):(limit<8?limit:8);
    CRPA_SRRecord *r=realloc(e->rec,cap*sizeof(*r));
    if(!r){free(e->rec);e->rec=NULL;e->n=e->cap=0;e->overflow=1;return;}
    e->rec=r;e->cap=cap;
  }
  e->rec[e->n++]=(CRPA_SRRecord){{i,j,k},v};
}

static int short_pair(const CRPA_Pair *p,const CRPA_Pair *s,const CRPA_AO *ao,
                   const CRPA_Grid *g,const CRPA_Sample *sample,size_t ns,
                   const double a[3][3],const double b[3][3],const double q[3],
                   CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *o,
                   dcomplex *out,CRPA_SRPair *entry,size_t limit)
{
  double D[3],rc=p->radius+s->radius+o->rcut,pi2=2*acos(-1.0);
  int lo[3],hi[3];
  out->r=out->i=0;
  if(entry&&entry->ready){
    for(size_t t=0;t<entry->n;t++){
      const CRPA_SRRecord *r=entry->rec+t;
      double phase=pi2*remainder(r->T[0]*q[0]+r->T[1]*q[1]+r->T[2]*q[2],1.0);
      out->r+=r->v*cos(phase);out->i+=r->v*sin(phase);
    }
    return !isfinite(out->r)||!isfinite(out->i);
  }
  for(int l=0;l<3;l++)D[l]=p->center[l]-s->center[l];
  for(int l=0;l<3;l++)
    if(integer_bounds(dot(D,b[l])/pi2,rc*norm(b[l])/pi2,lo+l,hi+l))return 1;
  for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++)
    for(int k=lo[2];k<=hi[2];k++){
      double T[3],x[3],v=0;
      for(int l=0;l<3;l++){T[l]=i*a[0][l]+j*a[1][l]+k*a[2][l];x[l]=D[l]-T[l];}
      if(norm(x)>rc)continue;
      for(size_t t=0;t<ns;t++){
        if(sample[t].charge==0)continue;
        v+=sample[t].charge*short_potential(sample[t].xyz,T,s,ao,g,orbital,ctx,o->eta);
      }
      cache_append(entry,limit,i,j,k,v);
      double phase=pi2*remainder(i*q[0]+j*q[1]+k*q[2],1.0);
      out->r+=v*cos(phase);out->i+=v*sin(phase);
    }
  if(entry&&!entry->overflow&&isfinite(out->r)&&isfinite(out->i))entry->ready=1;
  return !isfinite(out->r)||!isfinite(out->i);
}

static int coulomb_local(int rank,int nr,int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                 const double a[3][3],const double b[3][3],
                 const double qin[3],CRPA_Orbital orbital,void *ctx,
                 const CRPA_EwaldOptions *o,dcomplex *v,CRPA_CoulombCache *cache,int body_only)
{
  CRPA_Grid g={0};
  CRPA_Sample *samples=NULL;
  dcomplex *F=NULL;
  double q[3],vol,tmp[3],pi=acos(-1.0),pi2=2*pi;
  size_t ns;
  int bad=0,lo[3],hi[3],tile=32,used=0,next=0;
  if(np<=0||!pair||!ao||!a||!b||!qin||!orbital||!o||!v||
     o->nrad<2||o->npolar<2||o->nazimuth<2||
     !isfinite(o->eta)||o->eta<=0||!isfinite(o->rcut)||o->rcut<=0||
     !isfinite(o->gcut)||o->gcut<=0||
     (size_t)np>SIZE_MAX/(size_t)np/sizeof(*v))return 1;
  cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
  if(!isfinite(vol)||vol<=0)return 1;
  for(int l=0;l<3;l++){
    if(!isfinite(qin[l]))return 1;
    q[l]=remainder(qin[l],1.0);
    for(int m=0;m<3;m++)
      if(!isfinite(dot(a[l],b[m]))||fabs(dot(a[l],b[m])-pi2*(l==m))>1e-8)return 1;
    if(integer_bounds(-q[l],o->gcut*norm(a[l])/pi2,lo+l,hi+l))return 1;
  }
  if(!body_only&&q[0]==0&&q[1]==0&&q[2]==0)return 1; /* Gamma needs its own policy. */
  g.nr=o->nrad;g.nu=o->npolar;g.nphi=o->nazimuth;
  if((size_t)g.nr>SIZE_MAX/(size_t)g.nu/(size_t)g.nphi)return 1;
  ns=(size_t)g.nr*g.nu*g.nphi;
  if(ns>SIZE_MAX/(size_t)np/sizeof(*samples))return 1;
  if((size_t)np>SIZE_MAX/(size_t)tile/sizeof(*F))return 1;
  g.r=malloc((size_t)g.nr*sizeof(double));g.wr=malloc((size_t)g.nr*sizeof(double));
  g.u=malloc((size_t)g.nu*sizeof(double));g.wu=malloc((size_t)g.nu*sizeof(double));
  g.cp=malloc((size_t)g.nphi*sizeof(double));g.sp=malloc((size_t)g.nphi*sizeof(double));
  samples=malloc((size_t)np*ns*sizeof(*samples));F=malloc((size_t)np*tile*sizeof(*F));
  if(!g.r||!g.wr||!g.u||!g.wu||!g.cp||!g.sp||!samples||!F){bad=1;goto done;}
  if(gauss(g.nr,g.r,g.wr)||gauss(g.nu,g.u,g.wu)){bad=1;goto done;}
  for(int m=0;m<g.nphi;m++){
    double phi=pi2*(m+0.5)/g.nphi;g.cp[m]=cos(phi);g.sp[m]=sin(phi);
  }
  memset(v,0,(size_t)np*np*sizeof(*v));
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int ip=0;ip<np;ip++){
    if(!isfinite(pair[ip].radius)||pair[ip].radius<=0)bad=1;
    else bad|=sample(pair+ip,ao,&g,orbital,ctx,samples+(size_t)ip*ns);
  }
  if(bad)goto done;
  /* Compute one triangle; convergence of the local quadrature controls
     deviations from the Hermitian continuum integral. */
  #pragma omp parallel for reduction(|:bad) schedule(dynamic,1)
  for(int J=0;J<np;J++){
    if(J%nr!=rank)continue;
    for(int ip=0;ip<=J;ip++){
    dcomplex z;
    if(short_pair(pair+ip,pair+J,ao,&g,samples+(size_t)ip*ns,ns,a,b,q,orbital,ctx,o,&z,
                  cache_entry(cache,ip,J),cache?cache->limit:0))
      {bad=1;z.r=z.i=0;}
    if(ip==J)z.i=0;
    v[ip+(size_t)J*np]=z;
    }
  }
  if(bad)goto done;
  /* Auxiliary long-range Green-function sum, not a PW response basis. */
  for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++)
    for(int k=lo[2];k<=hi[2];k++){
      double K[3],k2,c;
      if(body_only&&i==0&&j==0&&k==0)continue;
      for(int l=0;l<3;l++)K[l]=(i+q[0])*b[0][l]+(j+q[1])*b[1][l]+(k+q[2])*b[2][l];
      k2=dot(K,K);if(k2>o->gcut*o->gcut)continue;
      if(k2<=0||!isfinite(k2)){bad=1;goto done;}
      int owner=next;next=(next+1==nr?0:next+1);
      if(owner!=rank)continue;
      c=4*pi/vol*exp(-k2/(4*o->eta*o->eta))/k2;
      if(!isfinite(c)){bad=1;goto done;}
      double scale=sqrt(c);
      #pragma omp parallel for schedule(static)
      for(int ip=0;ip<np;ip++){
        dcomplex z={0,0};
        const CRPA_Sample *s=samples+(size_t)ip*ns;
        for(size_t t=0;t<ns;t++){
          double x=dot(K,s[t].xyz);
          z.r+=s[t].charge*cos(x);z.i-=s[t].charge*sin(x);
        }
        F[ip+(size_t)used*np].r=scale*z.r;
        F[ip+(size_t)used*np].i=-scale*z.i;
      }
      if(++used==tile){add_long(np,used,F,v);used=0;}
    }
  if(used)add_long(np,used,F,v);
  for(size_t i=0;i<(size_t)np*np;i++)
    if(!isfinite(v[i].r)||!isfinite(v[i].i)){bad=1;break;}
done:
  free(g.r);free(g.wr);free(g.u);free(g.wu);free(g.cp);free(g.sp);free(samples);free(F);
  return bad;
}

static void complete_triangle(int np,dcomplex *v)
{
  #pragma omp parallel for schedule(static)
  for(int j=0;j<np;j++){
    v[j+(size_t)j*np].i=0;
    for(int i=0;i<j;i++){
      dcomplex z=v[i+(size_t)j*np];z.i=-z.i;v[j+(size_t)i*np]=z;
    }
  }
}

int CRPA_Coulomb(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                 const double a[3][3],const double b[3][3],
                 const double q[3],CRPA_Orbital orbital,void *ctx,
                 const CRPA_EwaldOptions *o,dcomplex *v)
{
  int bad=coulomb_local(0,1,np,pair,ao,a,b,q,orbital,ctx,o,v,NULL,0);
  if(!bad)complete_triangle(np,v);
  return bad;
}

/* Distribute the upper-triangle short-range columns and reciprocal terms.
   No collective calls inside OpenMP regions. The root owns the result;
   each rank still holds one dense working matrix, pending distributed
   matrix/pivoted-Cholesky development. */
static int coulomb_mpi(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,dcomplex *v,CRPA_CoulombCache *cache,int body_only)
{
  int rank,nr,bad,all;
  size_t n=0;
  dcomplex *local=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=root<0||root>=nr||np<=0||sizeof(dcomplex)!=2*sizeof(double)||
      (cache&&(cache->block||cache->rank!=rank||cache->nr!=nr||cache->np!=np))||
      (size_t)np>SIZE_MAX/(size_t)np/sizeof(dcomplex)||(rank==root&&!v);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  n=(size_t)np*np;
  local=rank==root?v:malloc(n*sizeof(*local));
  bad=!local;
  if(!bad)bad=coulomb_local(rank,nr,np,pair,ao,a,b,q,orbital,ctx,o,local,cache,body_only);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){
    if(rank!=root)free(local);return 1;
  }
  for(size_t off=0;off<n;){
    size_t count=n-off;
    if(count>INT_MAX/2)count=INT_MAX/2;
    if(MPI_Reduce(rank==root?MPI_IN_PLACE:local+off,
                  rank==root?v+off:NULL,(int)(2*count),MPI_DOUBLE,MPI_SUM,
                  root,comm)!=MPI_SUCCESS)bad=1;
    off+=count;
  }
  if(rank!=root)free(local);
  if(rank==root&&!bad)complete_triangle(np,v);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

int CRPA_CoulombCachedMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,dcomplex *v,CRPA_CoulombCache *cache)
{
  return coulomb_mpi(comm,root,np,pair,ao,a,b,q,orbital,ctx,o,v,cache,0);
}

int CRPA_CoulombBodyMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,dcomplex *v)
{
  return coulomb_mpi(comm,root,np,pair,ao,a,b,q,orbital,ctx,o,v,NULL,1);
}

int CRPA_CoulombMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   const double q[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,dcomplex *v)
{
  return CRPA_CoulombCachedMPI(comm,root,np,pair,ao,a,b,q,orbital,ctx,o,v,NULL);
}


extern void F77_NAME(zgemm,ZGEMM)(char*,char*,int*,int*,int*,dcomplex*,
       const dcomplex*,int*,const dcomplex*,int*,dcomplex*,dcomplex*,int*);

/* Local 2D block-cyclic Coulomb tile. Upper triangle is authoritative.
   Only locally needed product samples and a bounded G tile are stored. */
int CRPA_CoulombTile(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                   const double a[3][3],const double b[3][3],
                   const double qin[3],CRPA_Orbital orbital,void *ctx,
                   const CRPA_EwaldOptions *o,int mr,int mc,int ld,
                   const int *rows,const int *cols,dcomplex *v,CRPA_CoulombCache *cache)
{
  CRPA_Grid g={0};
  CRPA_Sample *samples=NULL;
  dcomplex *F=NULL;
  int bad=0,lo[3],hi[3],used=0,tile=32;
  size_t ns,nlocal;
  double q[3],vol,tmp[3],pi=acos(-1.0),pi2=2*pi;
  if(np<=0||!pair||!ao||!a||!b||!qin||!orbital||!o||!v||
     mr<0||mc<0||ld<(mr>0?mr:1)||o->nrad<2||o->npolar<2||o->nazimuth<2||
     !isfinite(o->eta)||o->eta<=0||!isfinite(o->rcut)||o->rcut<=0||
     !isfinite(o->gcut)||o->gcut<=0)return 1;
  if(!mr||!mc)return 0;
  if(!rows||!cols||(size_t)mr>SIZE_MAX-(size_t)mc||
     (size_t)ld>SIZE_MAX/(size_t)mc/sizeof(*v)||
     (cache&&(!cache->block||cache->np!=np||cache->nentry!=(size_t)mr*mc)))return 1;
  cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
  if(!isfinite(vol)||vol<=0)return 1;
  for(int l=0;l<3;l++){
    if(!isfinite(qin[l]))return 1;
    q[l]=remainder(qin[l],1.0);
    for(int m=0;m<3;m++)
      if(!isfinite(dot(a[l],b[m]))||fabs(dot(a[l],b[m])-pi2*(l==m))>1e-8)return 1;
    if(integer_bounds(-q[l],o->gcut*norm(a[l])/pi2,lo+l,hi+l))return 1;
  }
  if(q[0]==0&&q[1]==0&&q[2]==0)return 1;
  g.nr=o->nrad;g.nu=o->npolar;g.nphi=o->nazimuth;
  if((size_t)g.nr>SIZE_MAX/(size_t)g.nu/(size_t)g.nphi)return 1;
  ns=(size_t)g.nr*g.nu*g.nphi;nlocal=(size_t)mr+mc;
  if(ns>SIZE_MAX/nlocal/sizeof(*samples)||nlocal>SIZE_MAX/(size_t)tile/sizeof(*F))return 1;
  g.r=malloc((size_t)g.nr*sizeof(double));g.wr=malloc((size_t)g.nr*sizeof(double));
  g.u=malloc((size_t)g.nu*sizeof(double));g.wu=malloc((size_t)g.nu*sizeof(double));
  g.cp=malloc((size_t)g.nphi*sizeof(double));g.sp=malloc((size_t)g.nphi*sizeof(double));
  samples=malloc(nlocal*ns*sizeof(*samples));F=malloc(nlocal*tile*sizeof(*F));
  if(!g.r||!g.wr||!g.u||!g.wu||!g.cp||!g.sp||!samples||!F){bad=1;goto done;}
  if(gauss(g.nr,g.r,g.wr)||gauss(g.nu,g.u,g.wu)){bad=1;goto done;}
  for(int m=0;m<g.nphi;m++){
    double phi=pi2*(m+0.5)/g.nphi;g.cp[m]=cos(phi);g.sp[m]=sin(phi);
  }
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(size_t i=0;i<nlocal;i++){
    int ip=i<(size_t)mr?rows[i]:cols[i-mr];
    if(ip<0||ip>=np||!isfinite(pair[ip].radius)||pair[ip].radius<=0)bad=1;
    else bad|=sample(pair+ip,ao,&g,orbital,ctx,samples+i*ns);
  }
  if(bad)goto done;
  memset(v,0,(size_t)ld*mc*sizeof(*v));
  #pragma omp parallel for reduction(|:bad) schedule(dynamic,1)
  for(int j=0;j<mc;j++)for(int i=0;i<mr;i++){
    int ip=rows[i],jp=cols[j];
    if(ip>jp)continue;
    dcomplex z;
    CRPA_SRPair *e=cache?cache->entry+i+(size_t)j*mr:NULL;
    if(short_pair(pair+ip,pair+jp,ao,&g,samples+(size_t)i*ns,ns,a,b,q,orbital,ctx,o,
                  &z,e,cache?cache->limit:0)){bad=1;continue;}
    if(ip==jp)z.i=0;
    v[i+(size_t)j*ld]=z;
  }
  if(bad)goto done;
  /* Each tile owns its entries: no full-matrix reduction or replication.
     Form factors for row/column indices can be reused within this rank. */
  for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++)
    for(int k=lo[2];k<=hi[2];k++){
      double K[3],k2,c;
      for(int l=0;l<3;l++)K[l]=(i+q[0])*b[0][l]+(j+q[1])*b[1][l]+(k+q[2])*b[2][l];
      k2=dot(K,K);if(k2>o->gcut*o->gcut)continue;
      if(k2<=0||!isfinite(k2)){bad=1;goto done;}
      c=4*pi/vol*exp(-k2/(4*o->eta*o->eta))/k2;
      if(!isfinite(c)){bad=1;goto done;}
      double scale=sqrt(c);
      #pragma omp parallel for schedule(static)
      for(size_t t=0;t<nlocal;t++){
        dcomplex z={0,0};const CRPA_Sample *s=samples+t*ns;
        for(size_t u=0;u<ns;u++){
          double x=dot(K,s[u].xyz);
          z.r+=s[u].charge*cos(x);z.i+=s[u].charge*sin(x);
        }
        size_t ix=t<(size_t)mr?t+(size_t)used*mr:
          (size_t)mr*tile+t-mr+(size_t)used*mc;
        F[ix].r=scale*z.r;F[ix].i=scale*z.i;
      }
      if(++used==tile){
        char n='N',h='C';dcomplex one={1,0};
        F77_NAME(zgemm,ZGEMM)(&n,&h,&mr,&mc,&used,&one,F,&mr,F+(size_t)mr*tile,&mc,&one,v,&ld);
        used=0;
      }
    }
  if(used){
    char n='N',h='C';dcomplex one={1,0};
    F77_NAME(zgemm,ZGEMM)(&n,&h,&mr,&mc,&used,&one,F,&mr,F+(size_t)mr*tile,&mc,&one,v,&ld);
  }
  for(int j=0;j<mc;j++)for(int i=0;i<mr;i++){
    dcomplex *z=v+i+(size_t)j*ld;
    if(rows[i]==cols[j])z->i=0;
    if(rows[i]<=cols[j]&&(!isfinite(z->r)||!isfinite(z->i)))bad=1;
  }
done:
  free(g.r);free(g.wr);free(g.u);free(g.wu);free(g.cp);free(g.sp);free(samples);free(F);
  return bad;
}


/* On-demand column generator. Keep local quadrature samples for a full
   factorization, not the full Coulomb matrix or np x nG form factors. */
typedef struct {double K[3],weight;dcomplex fp;} CRPA_GTerm;
struct CRPA_ColumnContext {
  int np,rank,nr,m;
  const CRPA_Pair *pair;
  const CRPA_AO *ao;
  const double (*a)[3],(*b)[3];
  double q[3];
  CRPA_Orbital orbital;
  void *ctx;
  CRPA_EwaldOptions o;
  CRPA_Grid g;
  size_t ns,ng;
  CRPA_Sample *samples,*pivot_sample;
  CRPA_GTerm *G;
  dcomplex *forms;
  CRPA_CoulombCache *cache;
};

void CRPA_ColumnClose(CRPA_ColumnContext *c)
{
  if(!c)return;
  free(c->g.r);free(c->g.wr);free(c->g.u);free(c->g.wu);
  free(c->g.cp);free(c->g.sp);free(c->samples);free(c->pivot_sample);
  free(c->forms);free(c->G);free(c);
}

static dcomplex column_form(const CRPA_Sample *s,size_t ns,const double K[3])
{
  dcomplex z={0,0};
  for(size_t t=0;t<ns;t++){
    double x=dot(K,s[t].xyz);
    z.r+=s[t].charge*cos(x);z.i-=s[t].charge*sin(x);
  }
  return z;
}

int CRPA_ColumnOpenCached(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                   const double a[3][3],const double b[3][3],const double qin[3],
                   CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *o,
                   int rank,int nr,CRPA_ColumnContext **out,CRPA_CoulombCache *cache)
{
  CRPA_ColumnContext *c=NULL;
  CRPA_Grid *g;
  int lo[3],hi[3],bad=0;
  double vol,tmp[3],pi=acos(-1.0),pi2=2*pi;
  size_t capacity=0;
  if(!out)return 1;
  *out=NULL;
  if(np<=0||!pair||!ao||!a||!b||!qin||!orbital||!o||
     nr<=0||rank<0||rank>=nr||o->nrad<2||o->npolar<2||o->nazimuth<2||
     !isfinite(o->eta)||o->eta<=0||!isfinite(o->rcut)||o->rcut<=0||
     !isfinite(o->gcut)||o->gcut<=0)return 1;
  if(cache&&(cache->block!=-1||cache->rank!=rank||cache->nr!=nr||cache->np!=np))return 1;
  int reuse=cache&&cache->column;
  if(reuse){
    c=cache->column;cache->column=NULL;
    if(c->pair!=pair||c->ao!=ao||c->ctx!=ctx||c->a!=a||c->b!=b||c->orbital!=orbital||
       c->o.nrad!=o->nrad||c->o.npolar!=o->npolar||c->o.nazimuth!=o->nazimuth||
       c->o.eta!=o->eta||c->o.rcut!=o->rcut||c->o.gcut!=o->gcut)goto fail;
    free(c->G);c->G=NULL;c->ng=0;free(c->forms);c->forms=NULL;
  }else{
    c=calloc(1,sizeof(*c));if(!c)return 1;
  }
  c->cache=cache;
  c->np=np;c->rank=rank;c->nr=nr;c->m=CRPA_LocalSize(np,1,rank,nr);
  c->pair=pair;c->ao=ao;c->a=a;c->b=b;c->orbital=orbital;c->ctx=ctx;c->o=*o;
  cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
  if(!isfinite(vol)||vol<=0)goto fail;
  for(int l=0;l<3;l++){
    if(!isfinite(qin[l]))goto fail;
    c->q[l]=remainder(qin[l],1.0);
    for(int j=0;j<3;j++)
      if(!isfinite(dot(a[l],b[j]))||fabs(dot(a[l],b[j])-pi2*(l==j))>1e-8)goto fail;
    if(integer_bounds(-c->q[l],o->gcut*norm(a[l])/pi2,lo+l,hi+l))goto fail;
  }
  if(c->q[0]==0&&c->q[1]==0&&c->q[2]==0)goto fail;
  if(!c->m){if(cache)cache->column=c;*out=c;return 0;}
  if(!reuse){
  g=&c->g;g->nr=o->nrad;g->nu=o->npolar;g->nphi=o->nazimuth;
  if((size_t)g->nr>SIZE_MAX/(size_t)g->nu/(size_t)g->nphi)goto fail;
  c->ns=(size_t)g->nr*g->nu*g->nphi;
  if(c->ns>SIZE_MAX/(size_t)c->m/sizeof(*c->samples))goto fail;
  g->r=malloc((size_t)g->nr*sizeof(double));g->wr=malloc((size_t)g->nr*sizeof(double));
  g->u=malloc((size_t)g->nu*sizeof(double));g->wu=malloc((size_t)g->nu*sizeof(double));
  g->cp=malloc((size_t)g->nphi*sizeof(double));g->sp=malloc((size_t)g->nphi*sizeof(double));
  c->samples=malloc((size_t)c->m*c->ns*sizeof(*c->samples));
  c->pivot_sample=malloc(c->ns*sizeof(*c->pivot_sample));
  if(!g->r||!g->wr||!g->u||!g->wu||!g->cp||!g->sp||!c->samples||!c->pivot_sample)goto fail;
  if(gauss(g->nr,g->r,g->wr)||gauss(g->nu,g->u,g->wu))goto fail;
  for(int j=0;j<g->nphi;j++){
    double x=pi2*(j+0.5)/g->nphi;g->cp[j]=cos(x);g->sp[j]=sin(x);
  }
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int i=0;i<c->m;i++){
    int ip=CRPA_GlobalIndex(i,1,rank,nr);
    if(!isfinite(pair[ip].radius)||pair[ip].radius<=0)bad=1;
    else bad|=sample(pair+ip,ao,g,orbital,ctx,c->samples+(size_t)i*c->ns);
  }
  if(bad)goto fail;
  }
  for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++)
    for(int k=lo[2];k<=hi[2];k++){
      CRPA_GTerm t={{0,0,0},0,{0,0}};
      for(int l=0;l<3;l++)t.K[l]=(i+c->q[0])*b[0][l]+(j+c->q[1])*b[1][l]+(k+c->q[2])*b[2][l];
      double k2=dot(t.K,t.K);
      if(k2>o->gcut*o->gcut)continue;
      if(k2<=0||!isfinite(k2))goto fail;
      t.weight=4*pi/vol*exp(-k2/(4*o->eta*o->eta))/k2;
      if(!isfinite(t.weight))goto fail;
      if(c->ng==capacity){
        size_t cap=capacity?capacity*2:128;
        if(cap<capacity||cap>SIZE_MAX/sizeof(*c->G))goto fail;
        CRPA_GTerm *newg=realloc(c->G,cap*sizeof(*newg));if(!newg)goto fail;
        c->G=newg;capacity=cap;
      }
      c->G[c->ng++]=t;
    }
  if(cache&&c->ng&&c->ng<=cache->form_budget/sizeof(dcomplex)/(size_t)c->m){
    c->forms=malloc((size_t)c->m*c->ng*sizeof(*c->forms));
    if(c->forms){
      #pragma omp parallel for schedule(static)
      for(int i=0;i<c->m;i++)for(size_t ig=0;ig<c->ng;ig++)
        c->forms[(size_t)i*c->ng+ig]=column_form(c->samples+(size_t)i*c->ns,c->ns,c->G[ig].K);
    }
  }
  if(cache)cache->column=c;
  *out=c;return 0;
fail:
  CRPA_ColumnClose(c);return 1;
}
int CRPA_ColumnOpen(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                    const double a[3][3],const double b[3][3],const double q[3],
                    CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *o,
                    int rank,int nr,CRPA_ColumnContext **out)
{
  return CRPA_ColumnOpenCached(np,pair,ao,a,b,q,orbital,ctx,o,rank,nr,out,NULL);
}

int CRPA_ColumnEvaluate(CRPA_ColumnContext *c,int pivot,dcomplex *out)
{
  int bad=0;
  if(!c||!out||pivot< -1||pivot>=c->np)return 1;
  if(!c->m)return 0;
  if(pivot>=0){
    if(pivot%c->nr==c->rank)
      memcpy(c->pivot_sample,c->samples+(size_t)(pivot/c->nr)*c->ns,c->ns*sizeof(*c->samples));
    else if(!isfinite(c->pair[pivot].radius)||c->pair[pivot].radius<=0||
            sample(c->pair+pivot,c->ao,&c->g,c->orbital,c->ctx,c->pivot_sample))return 1;
    #pragma omp parallel for schedule(static)
    for(size_t g=0;g<c->ng;g++)
      c->G[g].fp=c->forms&&pivot%c->nr==c->rank?
        c->forms[(size_t)(pivot/c->nr)*c->ng+g]:column_form(c->pivot_sample,c->ns,c->G[g].K);
  }
  #pragma omp parallel for reduction(|:bad) schedule(dynamic,1)
  for(int i=0;i<c->m;i++){
    int ip=CRPA_GlobalIndex(i,1,c->rank,c->nr),jp=pivot<0?ip:pivot;
    const CRPA_Sample *s=c->samples+(size_t)i*c->ns;
    dcomplex z={0,0};
    CRPA_SRPair *entry=column_entry(c->cache,i,ip,jp);
    size_t limit=entry?c->cache->limit:0;
    /* Match the dense upper-triangle convention, including quadrature
       orientation. For lower entries take the Hermitian conjugate. */
    if(ip<=jp){
      bad|=short_pair(c->pair+ip,c->pair+jp,c->ao,&c->g,s,c->ns,
                      c->a,c->b,c->q,c->orbital,c->ctx,&c->o,&z,entry,limit);
    }else{
      bad|=short_pair(c->pair+jp,c->pair+ip,c->ao,&c->g,c->pivot_sample,c->ns,
                      c->a,c->b,c->q,c->orbital,c->ctx,&c->o,&z,entry,limit);
      z.i=-z.i;
    }
    for(size_t g=0;g<c->ng;g++){
      const CRPA_GTerm *t=c->G+g;
      dcomplex f=c->forms?c->forms[(size_t)i*c->ng+g]:column_form(s,c->ns,t->K),h=pivot<0?f:t->fp;
      z.r+=t->weight*(f.r*h.r+f.i*h.i);
      z.i+=t->weight*(f.r*h.i-f.i*h.r);
    }
    if(ip==jp)z.i=0;
    if(!isfinite(z.r)||!isfinite(z.i))bad=1;
    out[i]=z;
  }
  return bad;
}


/* Evaluate local product monopoles and form factors on the same quadrature
   as the Coulomb kernels. Keep the small-K correction separate from Q. */
int CRPA_ProductFormFactors(int np,const CRPA_Pair *pair,const CRPA_AO *ao,
                  const double K[3],CRPA_Orbital orbital,void *ctx,
                  const CRPA_EwaldOptions *o,double *Q,dcomplex *F)
{
  CRPA_Grid g={0};CRPA_Sample *samples=NULL;
  size_t ns;
  int bad=0,nt=1;
  double pi2=2*acos(-1.0);
  if(np<=0||!pair||!ao||!K||!orbital||!o||!Q||!F||
     o->nrad<2||o->npolar<2||o->nazimuth<2)return 1;
  for(int l=0;l<3;l++)if(!isfinite(K[l]))return 1;
  g.nr=o->nrad;g.nu=o->npolar;g.nphi=o->nazimuth;
  if((size_t)g.nr>SIZE_MAX/(size_t)g.nu/(size_t)g.nphi)return 1;
  ns=(size_t)g.nr*g.nu*g.nphi;
  /* One quadrature buffer per worker, rather than one per product. */
  #ifdef _OPENMP
  nt=omp_get_max_threads();
  #endif
  if(nt<=0||ns>SIZE_MAX/(size_t)nt/sizeof(*samples))return 1;
  g.r=malloc((size_t)g.nr*sizeof(double));g.wr=malloc((size_t)g.nr*sizeof(double));
  g.u=malloc((size_t)g.nu*sizeof(double));g.wu=malloc((size_t)g.nu*sizeof(double));
  g.cp=malloc((size_t)g.nphi*sizeof(double));g.sp=malloc((size_t)g.nphi*sizeof(double));
  samples=malloc(ns*(size_t)nt*sizeof(*samples));
  if(!g.r||!g.wr||!g.u||!g.wu||!g.cp||!g.sp||!samples){bad=1;goto done;}
  if(gauss(g.nr,g.r,g.wr)||gauss(g.nu,g.u,g.wu)){bad=1;goto done;}
  for(int j=0;j<g.nphi;j++){
    double x=pi2*(j+0.5)/g.nphi;g.cp[j]=cos(x);g.sp[j]=sin(x);
  }
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int ip=0;ip<np;ip++){
    int tid=0;
    #ifdef _OPENMP
    tid=omp_get_thread_num();
    #endif
    CRPA_Sample *t=samples+(size_t)tid*ns;
    double charge=0,dr=0,di=0;
    if(!isfinite(pair[ip].radius)||pair[ip].radius<=0||
       sample(pair+ip,ao,&g,orbital,ctx,t)){bad=1;continue;}
    for(size_t j=0;j<ns;j++){
      double x=dot(K,t[j].xyz),h=sin(0.5*x);
      charge+=t[j].charge;
      dr-=2*t[j].charge*h*h;
      di-=t[j].charge*sin(x);
    }
    Q[ip]=charge;F[ip]=(dcomplex){charge+dr,di};
    if(!isfinite(Q[ip])||!isfinite(F[ip].r)||!isfinite(F[ip].i))bad=1;
  }
done:
  free(g.r);free(g.wr);free(g.u);free(g.wu);free(g.cp);free(g.sp);free(samples);
  return bad;
}

/* The finite-q head is exactly the G=0 term of the chosen Ewald split,
   not the undamped 4*pi/q^2 term of a different decomposition. */
int CRPA_HeadWeight(const double a[3][3],const double b[3][3],
                    const double q[3],const CRPA_EwaldOptions *o,
                    double K[3],double *weight)
{
  double x[3],tmp[3],vol,k2,pi=acos(-1.0);
  if(!a||!b||!q||!o||!K||!weight||!isfinite(o->eta)||o->eta<=0||
     !isfinite(o->gcut)||o->gcut<=0)return 1;
  cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
  if(!isfinite(vol)||vol<=0)return 1;
  for(int l=0;l<3;l++){
    if(!isfinite(q[l]))return 1;
    x[l]=remainder(q[l],1.0);
    for(int j=0;j<3;j++)
      if(!isfinite(dot(a[l],b[j]))||fabs(dot(a[l],b[j])-2*pi*(l==j))>1e-8)return 1;
  }
  for(int l=0;l<3;l++)K[l]=x[0]*b[0][l]+x[1]*b[1][l]+x[2]*b[2][l];
  k2=dot(K,K);if(!isfinite(k2)||k2<=0)return 1;
  *weight=k2>o->gcut*o->gcut?0:4*pi/vol*exp(-k2/(4*o->eta*o->eta))/k2;
  return !isfinite(*weight);
}

/* Exact Gamma zero-mean periodic Green function within the chosen
   quadrature/cutoffs. This is NOT a Gamma-cell average of screened U. */
int CRPA_GammaNeutralMPI(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
                   const CRPA_AO *ao,const double a[3][3],const double b[3][3],
                   CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *o,dcomplex *v)
{
  const double q[3]={0,0,0};double *Q=NULL;dcomplex *F=NULL;
  int rank,bad=0,all;
  MPI_Comm_rank(comm,&rank);
  if(CRPA_CoulombBodyMPI(comm,root,np,pair,ao,a,b,q,orbital,ctx,o,v))return 1;
  if(rank==root){
    double tmp[3],vol,coef;
    cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
    coef=acos(-1.0)/vol/o->eta/o->eta;
    Q=malloc((size_t)np*sizeof(*Q));F=malloc((size_t)np*sizeof(*F));
    bad=!Q||!F||!isfinite(coef);
    if(!bad)bad=CRPA_ProductFormFactors(np,pair,ao,q,orbital,ctx,o,Q,F);
    if(!bad){
      /* Remove the spatial average of the short-range Ewald kernel. */
      #pragma omp parallel for reduction(|:bad) schedule(static)
      for(int j=0;j<np;j++)for(int i=0;i<np;i++){
        dcomplex *z=v+i+(size_t)j*np;
        z->r-=coef*Q[i]*Q[j];
        if(!isfinite(z->r)||!isfinite(z->i))bad=1;
      }
    }
  }
  free(Q);free(F);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

/* Reciprocal Coulomb backend: real local product multipoles.
   No transition-density PW transform or dense np-by-np matrix. */
typedef struct {
  int sp[2],orb[2],ao[2],ell[2],mag[2],mul[2],ip;
  double delta[3],offset[2][3],radius;
} CRPA_FTKey;
typedef struct {int id,row;} CRPA_FTRow;
struct CRPA_ReciprocalTable {
  int np,nu,nk,lmax,nlm,node_rank,exchange,covariant;
  double dk,*coef,*center;
  double harmonic_norm[289]; /* Positive-m normalization, immutable after setup. */
  int *id;
  MPI_Comm node,leaders;
  MPI_Win win;
};
static int ft_keycmp(const void *va,const void *vb)
{
  const CRPA_FTKey *a=va,*b=vb;
  for(int j=0;j<2;j++){
    if(a->sp[j]!=b->sp[j])return a->sp[j]<b->sp[j]?-1:1;
    if(a->orb[j]!=b->orb[j])return a->orb[j]<b->orb[j]?-1:1;
  }
  for(int j=0;j<3;j++)if(a->delta[j]!=b->delta[j])return a->delta[j]<b->delta[j]?-1:1;
  if(a->radius!=b->radius)return a->radius<b->radius?-1:1;
  return 0;
}
static int ft_rowcmp(const void *va,const void *vb)
{
  const CRPA_FTRow *a=va,*b=vb;
  return (a->id>b->id)-(a->id<b->id);
}
/* Real harmonics, positive associated Legendre functions (no CS phase).
   M=+m uses cosine, M=-m sine. */
static void ft_harmonics_impl(int L,double u,double phi,double *Y,const double *normalization)
{
  double s=sqrt(fmax(0,1-u*u)),pmm=1,pi=acos(-1.0);
  for(int m=0;m<=L;m++){
    if(m)pmm*=(2*m-1)*s;
    double prev=0,p=pmm,cp=cos(m*phi),sp=sin(m*phi);
    for(int l=m;l<=L;l++){
      if(l>m){double z=((2*l-1)*u*p-(l+m-1)*prev)/(l-m);prev=p;p=z;}
      int i=l*l+l;
      double norm=normalization?normalization[i+m]:
        sqrt((2*l+1)/(4*pi)*exp(lgamma(l-m+1.0)-lgamma(l+m+1.0)));
      if(!m)Y[i]=norm*p;
      else{double z=sqrt(2.0)*norm*p;Y[i+m]=z*cp;Y[i-m]=z*sp;}
    }
  }
}
static void ft_harmonics(int L,double u,double phi,double *Y)
{
  ft_harmonics_impl(L,u,phi,Y,NULL);
}
/* Check the actual Gauss-Legendre / azimuth node set, not just the
   continuum rotational invariance of the spherical integral. */
int CRPA_AngularClosed(const CRPA_EwaldOptions *e,const double O[3][3])
{
  int nu=e->ft_nu,nphi=e->ft_nphi,bad=0;
  if(nu<2||nphi<3)return 0;
  double *u=malloc((size_t)nu*sizeof(*u)),*w=malloc((size_t)nu*sizeof(*w));
  if(!u||!w||gauss(nu,u,w)){free(u);free(w);return 0;}
  const double pi2=2*acos(-1.0),eps=64*DBL_EPSILON*((double)nu+nphi);
  for(int i=0;i<nu&&!bad;i++)for(int j=0;j<nphi&&!bad;j++){
    double phi=pi2*(j+0.5)/nphi,s=sqrt(fmax(0,1-u[i]*u[i])),
           x[3]={s*cos(phi),s*sin(phi),u[i]},y[3];
    for(int l=0;l<3;l++)y[l]=dot(O[l],x);
    int k=0;
    for(int h=1;h<nu;h++)if(fabs(u[h]-y[2])<fabs(u[k]-y[2]))k=h;
    double v=atan2(y[1],y[0])*nphi/pi2-0.5;
    if(fabs(u[k]-y[2])>eps||fabs(v-round(v))>eps*nphi||
       fabs(w[k]-w[i])>eps*fmax(w[k],w[i]))bad=1;
  }
  free(u);free(w);return !bad;
}
/* Degree <= 6 polynomial angular products: 4-point Gauss-Legendre
   times 8 azimuths integrate the s/p/d/f rotation representation.
   This constructs a basis rotation, not a new Coulomb quadrature. */
int CRPA_HarmonicRotation(const double O[3][3],double H[4][7][7])
{
  double u[4],w[4],pi2=2*acos(-1.0);
  if(gauss(4,u,w))return 1;
  memset(H,0,4*7*7*sizeof(double));
  for(int i=0;i<4;i++)for(int j=0;j<8;j++){
    double phi=pi2*(j+0.5)/8,s=sqrt(fmax(0,1-u[i]*u[i])),
           x[3]={s*cos(phi),s*sin(phi),u[i]},y[3]={0},Y[16],Z[16];
    for(int l=0;l<3;l++)for(int m=0;m<3;m++)y[l]+=O[m][l]*x[m];
    ft_harmonics(3,u[i],phi,Y);
    ft_harmonics(3,fmax(-1,fmin(1,y[2])),atan2(y[1],y[0]),Z);
    for(int l=0;l<4;l++)for(int a=0;a<2*l+1;a++)for(int b=0;b<2*l+1;b++)
      H[l][a][b]+=w[i]*pi2/8*Y[l*l+a]*Z[l*l+b];
  }
  for(int l=0;l<4;l++)for(int a=0;a<2*l+1;a++)for(int b=0;b<2*l+1;b++){
    double x=0;for(int m=0;m<2*l+1;m++)x+=H[l][m][a]*H[l][m][b];
    if(!isfinite(x)||fabs(x-(a==b))>64*DBL_EPSILON*32)return 1;
  }
  return 0;
}

static int ft_agree(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

static void ft_mpi(MPI_Comm comm,int rc);

/* The K=0 radial transform has j_0(0)=1 and j_l(0)=0 for l>0.
   Undo the spherical-harmonic normalization without the Coulomb weight. */
int CRPA_ReciprocalOverlapCheck(MPI_Comm comm,int root,const CRPA_ReciprocalTable *t,
    const CRPA_Pair *pair,int nk,const CRPA_State *state)
{
  int rank,nrank,bad=0,na=0,nb=0,loc[3]={0,0,0};
  double diag=0,off=0,sumsq=0,stats[3]={0,0,0},total=0;
  struct {double value;int rank;} worst={-1,0},global;
  dcomplex *S=NULL,*SC=NULL,*M=NULL;
  double *s=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nrank);
  worst.rank=rank;
  bad=!t||!pair||!state||nk<=0;
  if(!bad){
    na=state[0].nao;nb=state[0].nb;
    bad=state[0].nspinor!=0||na<=0||nb<=0||
        (size_t)na>SIZE_MAX/sizeof(dcomplex)/(size_t)na||
        (size_t)na>SIZE_MAX/sizeof(dcomplex)/(size_t)nb||
        (size_t)nb>SIZE_MAX/sizeof(dcomplex)/(size_t)nb||
        (size_t)t->np>SIZE_MAX/sizeof(double);
  }
  if(ft_agree(comm,bad)){
    if(rank==root)fprintf(stderr,"CRPA: OverlapCheck currently supports scalar nonmagnetic periodic states only\n");
    return 1;
  }
  if(rank<nk){
    S=malloc((size_t)na*na*sizeof(*S));
    SC=malloc((size_t)na*nb*sizeof(*SC));
    M=malloc((size_t)nb*nb*sizeof(*M));
    s=malloc((size_t)t->np*sizeof(*s));
    bad=!S||!SC||!M||!s;
  }
  if(ft_agree(comm,bad)){bad=1;goto done;}
  if(rank<nk){
    const double pi=acos(-1.0),norm0=sqrt(4*pi);
    for(int p=0;p<t->np;p++){
      s[p]=norm0*t->coef[(size_t)t->id[p]*t->nlm*t->nk];
      if(!isfinite(s[p])||pair[p].mu<0||pair[p].mu>=na||pair[p].nu<0||pair[p].nu>=na)bad=1;
    }
    for(int k=rank;k<nk&&!bad;k+=nrank){
      const CRPA_State *v=state+k;
      if(!v->C||v->nao!=na||v->nb!=nb||v->nspinor){bad=1;break;}
      memset(S,0,(size_t)na*na*sizeof(*S));
      for(int p=0;p<t->np;p++){
        const int *R=pair[p].R;
        double phase=2*pi*remainder(v->k[0]*R[0]+v->k[1]*R[1]+v->k[2]*R[2],1.0);
        dcomplex *z=S+pair[p].mu+(size_t)pair[p].nu*na;
        z->r+=s[p]*cos(phase);z->i+=s[p]*sin(phase);
      }
      char N='N',C='C';dcomplex one={1,0},zero={0,0};
      F77_NAME(zgemm,ZGEMM)(&N,&N,&na,&nb,&na,&one,S,&na,v->C,&na,&zero,SC,&na);
      F77_NAME(zgemm,ZGEMM)(&C,&N,&nb,&nb,&na,&one,v->C,&na,SC,&na,&zero,M,&nb);
      for(int j=0;j<nb;j++)for(int i=0;i<nb;i++){
        dcomplex z=M[i+(size_t)j*nb];
        double d=hypot(z.r-(i==j),z.i);
        if(!isfinite(d)){bad=1;continue;}
        if(i==j)diag=fmax(diag,d);else off=fmax(off,d);
        sumsq+=d*d;
        if(d>worst.value){worst.value=d;loc[0]=k+1;loc[1]=i+1;loc[2]=j+1;}
      }
    }
  }
  if(ft_agree(comm,bad||!isfinite(sumsq))){bad=1;goto done;}
  {
    double local[2]={diag,off};
    ft_mpi(comm,MPI_Reduce(local,stats,2,MPI_DOUBLE,MPI_MAX,root,comm));
    ft_mpi(comm,MPI_Reduce(&sumsq,&total,1,MPI_DOUBLE,MPI_SUM,root,comm));
    ft_mpi(comm,MPI_Allreduce(&worst,&global,1,MPI_DOUBLE_INT,MPI_MAXLOC,comm));
    ft_mpi(comm,MPI_Bcast(loc,3,MPI_INT,global.rank,comm));
    if(rank==root){
      printf("[cRPA] PAO overlap check: primary scalar mesh nk=%d nb=%d max_diag=%.12e max_offdiag=%.12e max_abs=%.12e rms=%.12e worst_k=%d bands=%d %d\n",
          nk,nb,stats[0],stats[1],global.value,sqrt(total/((double)nk*nb*nb)),loc[0],loc[1],loc[2]);
      fflush(stdout);
    }
  }
done:
  free(S);free(SC);free(M);free(s);
  return bad;
}
static void ft_mpi(MPI_Comm comm,int rc){if(rc!=MPI_SUCCESS)MPI_Abort(comm,rc);}
void CRPA_ReciprocalFree(CRPA_ReciprocalTable *t)
{
  if(!t)return;
  if(t->win!=MPI_WIN_NULL){MPI_Win_unlock_all(t->win);MPI_Win_free(&t->win);}
  if(t->leaders!=MPI_COMM_NULL)MPI_Comm_free(&t->leaders);
  if(t->node!=MPI_COMM_NULL)MPI_Comm_free(&t->node);
  free(t->id);free(t->center);free(t);
}
#ifdef CRPA_FT_OPENMX
extern void Spherical_Bessel(double,int,double*,double*);
extern void F77_NAME(dgemm,DGEMM)(char*,char*,int*,int*,int*,double*,const double*,int*,const double*,int*,double*,double*,int*);

/* One radial quadrature and spherical Bessel transform matrix per support
   radius. The OpenMX Bessel implementation is the one used by FT_ProductPAO. */
typedef struct {double radius,*r,*H;} CRPA_FTRadius;
static int ft_radius(CRPA_FTRadius *g,int nr,int nk,int L,double dk,
                      const double *x,const double *w)
{
  g->r=malloc((size_t)nr*sizeof(double));
  g->H=malloc((size_t)(L+1)*nk*nr*sizeof(double));
  if(!g->r||!g->H)return 1;
  for(int i=0;i<nr;i++)g->r[i]=0.5*g->radius*(1+x[i]);
  #pragma omp parallel for schedule(static)
  for(int k=0;k<nk;k++)for(int i=0;i<nr;i++){
    double r=g->r[i],j[32],dj[32],v=0.5*g->radius*w[i]*r*r;
    if(k==0){j[0]=1;for(int l=1;l<=L;l++)j[l]=0;}
    else Spherical_Bessel(k*dk*r,L,j,dj);
    for(int l=0;l<=L;l++)g->H[(size_t)l*nk*nr+k+(size_t)i*nk]=v*j[l];
  }
  return 0;
}
static int ft_product(const CRPA_FTKey *p,const CRPA_AO *ao,
    CRPA_Orbital orbital,void *ctx,CRPA_Radial radial,
    const CRPA_FTRadius *g,int nr,int nk,int L,int nang,
    const double *directions,const double *Y,const double *WY,
    double *dens,double *proj,double *out)
{
  int nlm=(L+1)*(L+1),same=1;
  for(int j=0;j<3;j++)if(p->delta[j]!=0)same=0;
  int radial_mode=same&&radial&&p->mag[0]!=INT_MAX&&p->mag[1]!=INT_MAX;
  if(same&&p->ell[0]+p->ell[1]>L)return 1;
  if(radial_mode){
    /* Same-center Gaunt projection: exact angular quadrature for the
       polynomial product, reused with the OpenMX radial interpolation. */
    int i0=p->ell[0]*p->ell[0]+p->ell[0]+p->mag[0];
    int i1=p->ell[1]*p->ell[1]+p->ell[1]+p->mag[1];
    for(int h=0;h<nlm;h++){
      double a=0;
      for(int j=0;j<nang;j++)a+=Y[j+(size_t)i0*nang]*Y[j+(size_t)i1*nang]*WY[j+(size_t)h*nang];
      for(int i=0;i<nr;i++)proj[i+(size_t)h*nr]=a;
    }
    for(int i=0;i<nr;i++){
      double rr=radial(ctx,p->ao[0],g->r[i])*radial(ctx,p->ao[1],g->r[i]);
      if(!isfinite(rr))return 1;
      for(int h=0;h<nlm;h++)proj[i+(size_t)h*nr]*=rr;
    }
  }else{
    for(int i=0;i<nr;i++)for(int j=0;j<nang;j++){
      double x[3],y[3],z=0;
      for(int k=0;k<3;k++){double r=g->r[i]*directions[3*j+k];x[k]=r+p->offset[0][k];y[k]=r+p->offset[1][k];}
      if(dot(x,x)<=ao[p->ao[0]].rc*ao[p->ao[0]].rc&&dot(y,y)<=ao[p->ao[1]].rc*ao[p->ao[1]].rc)
        z=orbital(ctx,p->ao[0],x)*orbital(ctx,p->ao[1],y);
      if(!isfinite(z))return 1;
      dens[j+(size_t)i*nang]=z;
    }
    char T='T',N='N';double one=1,zero=0;
    F77_NAME(dgemm,DGEMM)(&T,&N,&nr,&nlm,&nang,&one,dens,&nang,WY,&nang,&zero,proj,&nr);
  }
  for(int l=0;l<=L;l++){
    char N='N';double one=1,zero=0;int nm=2*l+1;
    F77_NAME(dgemm,DGEMM)(&N,&N,&nk,&nm,&nr,&one,g->H+(size_t)l*nk*nr,&nk,
                         proj+(size_t)l*l*nr,&nr,&zero,out+(size_t)l*l*nk,&nk);
  }
  for(size_t i=0;i<(size_t)nlm*nk;i++)if(!isfinite(out[i]))return 1;
  return 0;
}

/* A shell-pair representative is evaluated with its separation along z.
   The azimuth dependence of two real PAOs times Y_LM is a trigonometric
   polynomial of degree <= l1+l2+L; the existing uniform azimuth rule
   integrates it exactly. The polar rule then depends only on separation.
   Rotate the complete shell tensor, not individual orbitals in isolation. */
typedef struct {const CRPA_FTKey *key;int id;double length;} CRPA_ShellIndex;
static int shell_compare(const void *va,const void *vb)
{
  const CRPA_ShellIndex *a=va,*b=vb;
  for(int h=0;h<2;h++){
    if(a->key->sp[h]!=b->key->sp[h])return a->key->sp[h]<b->key->sp[h]?-1:1;
    if(a->key->ell[h]!=b->key->ell[h])return a->key->ell[h]<b->key->ell[h]?-1:1;
    if(a->key->mul[h]!=b->key->mul[h])return a->key->mul[h]<b->key->mul[h]?-1:1;
  }
  if(a->key->radius!=b->key->radius)return a->key->radius<b->key->radius?-1:1;
  return (a->length>b->length)-(a->length<b->length);
}
static int shell_order(const void *va,const void *vb)
{
  int c=shell_compare(va,vb);if(c)return c;
  const CRPA_ShellIndex *a=va,*b=vb;
  for(int l=0;l<3;l++)if(a->key->delta[l]!=b->key->delta[l])
    return a->key->delta[l]<b->key->delta[l]?-1:1;
  return (a->id>b->id)-(a->id<b->id);
}
static int shell_frame(const double delta[3],double O[3][3])
{
  double z[3],x[3],y[3],r=norm(delta);
  if(!isfinite(r)||r<=0)return 1;
  for(int l=0;l<3;l++)z[l]=delta[l]/r;
  int h=0;for(int l=1;l<3;l++)if(fabs(z[l])<fabs(z[h]))h=l;
  for(int l=0;l<3;l++)x[l]=(l==h)-z[h]*z[l];
  r=norm(x);if(!(r>0))return 1;
  for(int l=0;l<3;l++)x[l]/=r;
  y[0]=z[1]*x[2]-z[2]*x[1];y[1]=z[2]*x[0]-z[0]*x[2];y[2]=z[0]*x[1]-z[1]*x[0];
  for(int l=0;l<3;l++){O[l][0]=x[l];O[l][1]=y[l];O[l][2]=z[l];}
  return 0;
}
static int shell_rotation(int L,int nang,const double *directions,const double *WY,
    const double delta[3],double *Z,double *H)
{
  double O[3][3];if(shell_frame(delta,O))return 1;
  for(int j=0;j<nang;j++){
    double x[3]={0},h[289];
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)x[a]+=O[b][a]*directions[3*(size_t)j+b];
    ft_harmonics(L,fmax(-1,fmin(1,x[2])),atan2(x[1],x[0]),h);
    for(int a=0;a<(L+1)*(L+1);a++)Z[j+(size_t)a*nang]=h[a];
  }
  size_t off=0;char T='T',N='N';double one=1,zero=0;
  for(int l=0;l<=L;l++){
    int nm=2*l+1;
    F77_NAME(dgemm,DGEMM)(&T,&N,&nm,&nm,&nang,&one,WY+(size_t)l*l*nang,&nang,
       Z+(size_t)l*l*nang,&nang,&zero,H+off,&nm);
    off+=(size_t)nm*nm;
  }
  return 0;
}
static size_t shell_h_offset(int l)
{
  size_t x=0;for(int j=0;j<l;j++)x+=(size_t)(2*j+1)*(2*j+1);return x;
}
static int shell_group(const CRPA_ShellIndex *ix,int n,const CRPA_AO *ao,int nao,
    CRPA_Orbital orbital,void *ctx,CRPA_Radial radial,const CRPA_FTRadius *g,
    int nr,int nk,int L,int nang,const double *directions,const double *Y,const double *WY,
    double *dens,double *proj,double *out,size_t stride)
{
  const CRPA_FTKey *p=ix[0].key;
  if(ix[0].length==0){
    for(int i=0;i<n;i++)if(ft_product(ix[i].key,ao,orbital,ctx,radial,g,nr,nk,L,nang,
         directions,Y,WY,dens,proj,out+(size_t)ix[i].id*stride))return 1;
    return 0;
  }
  int l1=p->ell[0],l2=p->ell[1],m1=2*l1+1,m2=2*l2+1,ns=m1*m2;
  int ids[2][7];double d=ix[0].length;
  if(l1<0||l1>3||l2<0||l2>3||stride>INT_MAX||
     stride>SIZE_MAX/(size_t)ns/sizeof(double))return 1;
  for(int h=0;h<2;h++)for(int a=0;a<2*p->ell[h]+1;a++){
    ids[h][a]=-1;
    for(int j=0;j<nao;j++)if(ao[j].atom==ao[p->ao[h]].atom&&
        ao[j].ell==p->ell[h]&&ao[j].radial==p->mul[h]&&ao[j].mag==a-p->ell[h]){
      ids[h][a]=j;break;
    }
    if(ids[h][a]<0)return 1;
  }
  double *base=malloc(stride*ns*sizeof(double)),*mixed=malloc(stride*sizeof(double));
  size_t hs=shell_h_offset(L+1),nlm=(size_t)(L+1)*(L+1);
  double *H=malloc(hs*sizeof(double)),*Z=malloc(nlm*nang*sizeof(double));
  int bad=!base||!mixed||!H||!Z;
  if(bad)goto done;
  CRPA_FTKey ref=*p;
  memset(ref.delta,0,sizeof(ref.delta));memset(ref.offset,0,sizeof(ref.offset));ref.delta[2]=d;
  double c=ao[p->ao[0]].rc==ao[p->ao[1]].rc?0.5*d:ao[p->ao[0]].rc<ao[p->ao[1]].rc?0:d;
  ref.offset[0][2]=c;ref.offset[1][2]=c-d;
  for(int b=0;b<m2&&!bad;b++)for(int a=0;a<m1&&!bad;a++){
    ref.ao[0]=ids[0][a];ref.ao[1]=ids[1][b];ref.mag[0]=a-l1;ref.mag[1]=b-l2;
    bad=ft_product(&ref,ao,orbital,ctx,radial,g,nr,nk,L,nang,directions,Y,WY,dens,proj,
                   base+(size_t)(a+b*m1)*stride);
  }
  for(int i=0;i<n&&!bad;i++){
    const CRPA_FTKey *k=ix[i].key;
    if(!i||memcmp(k->delta,ix[i-1].key->delta,sizeof(k->delta)))
      bad=shell_rotation(L,nang,directions,WY,k->delta,Z,H);
    if(bad)break;
    int a=k->mag[0]+l1,b=k->mag[1]+l2;
    if(a<0||a>=m1||b<0||b>=m2){bad=1;break;}
    const double *h1=H+shell_h_offset(l1),*h2=H+shell_h_offset(l2);
    double w[49];
    for(int y=0;y<m2;y++)for(int x=0;x<m1;x++)w[x+y*m1]=h1[a+(size_t)x*m1]*h2[b+(size_t)y*m2];
    char N='N',T='T';double one=1,zero=0;int rows=(int)stride,onecol=1;
    F77_NAME(dgemm,DGEMM)(&N,&N,&rows,&onecol,&ns,&one,base,&rows,w,&ns,&zero,mixed,&rows);
    for(int l=0;l<=L;l++){
      int nm=2*l+1;size_t off=(size_t)l*l*nk;
      F77_NAME(dgemm,DGEMM)(&N,&T,&nk,&nm,&nm,&one,mixed+off,&nk,H+shell_h_offset(l),&nm,
          &zero,out+(size_t)ix[i].id*stride+off,&nk);
    }
    for(size_t j=0;j<stride;j++)if(!isfinite(out[(size_t)ix[i].id*stride+j])){bad=1;break;}
  }
done:
  free(base);free(mixed);free(H);free(Z);return bad;
}
#endif

#ifdef CRPA_FT_OPENMX
/* CRPA_BuildPairs emits lexicographic (mu,nu,R) order. */
static int ft_pair_order(const void *va,const void *vb)
{
  const CRPA_Pair *a=va,*b=vb;
  if(a->mu!=b->mu)return a->mu<b->mu?-1:1;
  if(a->nu!=b->nu)return a->nu<b->nu?-1:1;
  for(int l=0;l<3;l++)if(a->R[l]!=b->R[l])return a->R[l]<b->R[l]?-1:1;
  return 0;
}
static int ft_reverse_pair(int np,const CRPA_Pair *pair,int ip)
{
  CRPA_Pair key=pair[ip];
  key.mu=pair[ip].nu;key.nu=pair[ip].mu;
  for(int l=0;l<3;l++)key.R[l]=-pair[ip].R[l];
  const CRPA_Pair *rev=bsearch(&key,pair,(size_t)np,sizeof(*pair),ft_pair_order);
  return rev?(int)(rev-pair):-1;
}
#endif
int CRPA_ReciprocalExchange(const CRPA_ReciprocalTable *t){return t&&t->exchange;}
int CRPA_ReciprocalCovariant(const CRPA_ReciprocalTable *t){return t&&t->covariant;}
const double *CRPA_ReciprocalCenter(const CRPA_ReciprocalTable *t,int ip)
{return t&&ip>=0&&ip<t->np?t->center+3*(size_t)ip:NULL;}

int CRPA_ReciprocalPrepare(MPI_Comm comm,int root,int np,const CRPA_Pair *pair,
    const CRPA_AO *ao,CRPA_Orbital orbital,void *ctx,CRPA_AOType type,
    CRPA_Radial radial,const CRPA_EwaldOptions *o,int exchange,int covariant,CRPA_ReciprocalTable **out)
{
#ifndef CRPA_FT_OPENMX
  (void)comm;(void)root;(void)np;(void)pair;(void)ao;(void)orbital;(void)ctx;(void)type;(void)radial;(void)o;(void)exchange;(void)covariant;
  if(out)*out=NULL;return 1;
#else
  int rank,nrank,localn,bad=0,nrad=0,nang=0,ngrid=0,nao=0,nshell=0;
  CRPA_ShellIndex *shell=NULL;int *shell_first=NULL;
  CRPA_ReciprocalTable *t=NULL;CRPA_FTKey *key=NULL,*unique=NULL;
  CRPA_FTRadius *gr=NULL;int *radius_id=NULL;
  double *xr=NULL,*wr=NULL,*xu=NULL,*wu=NULL,*directions=NULL,*Y=NULL,*WY=NULL;
  size_t stride=0,total=0;double start=MPI_Wtime();
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nrank);
  if(!out)return 1;
  *out=NULL;
  bad=np<=0||!pair||!ao||!orbital||!type||!o;
  if(!bad)bad=o->lmax<0||o->lmax>16||o->ft_nr<2||o->ft_nu<=o->lmax||
      o->ft_nphi<2*o->lmax+1||o->ft_nu>INT_MAX/o->ft_nphi||
      !isfinite(o->cutoff_ry)||o->cutoff_ry<=0||!isfinite(o->dk)||o->dk<=0||
      ceil(sqrt(o->cutoff_ry)/o->dk)>INT_MAX-3;
  if(ft_agree(comm,bad))return 1;
  nrad=o->ft_nr;nang=o->ft_nu*o->ft_nphi;
  t=calloc(1,sizeof(*t));key=malloc((size_t)np*sizeof(*key));unique=malloc((size_t)np*sizeof(*unique));
  radius_id=malloc((size_t)np*sizeof(*radius_id));gr=calloc((size_t)np,sizeof(*gr));
  bad=!t||!key||!unique||!radius_id||!gr;
  if(t){
    t->node=t->leaders=MPI_COMM_NULL;t->win=MPI_WIN_NULL;t->np=np;
    t->lmax=o->lmax;t->nlm=(o->lmax+1)*(o->lmax+1);
    const double pi=acos(-1.0);
    for(int l=0;l<=t->lmax;l++)for(int m=0;m<=l;m++)
      t->harmonic_norm[l*l+l+m]=sqrt((2*l+1)/(4*pi)*exp(lgamma(l-m+1.0)-lgamma(l+m+1.0)));
    t->nk=(int)ceil(sqrt(o->cutoff_ry)/o->dk)+1;if(t->nk<4)t->nk=4;
    t->dk=sqrt(o->cutoff_ry)/(t->nk-1);
    t->id=malloc((size_t)np*sizeof(*t->id));t->center=malloc((size_t)np*3*sizeof(double));
    bad|=!t->id||!t->center;
  }
  if(ft_agree(comm,bad))goto fail;
  /* Reverse products differ only by an integer cell translation. Use
     the identical local multipole expansion, not separately rounded keys. */
  if(exchange)for(int ip=0;ip<np;ip++)if(ft_reverse_pair(np,pair,ip)<0){exchange=0;break;}
  t->exchange=!ft_agree(comm,!exchange);
  for(int ip=0;ip<np;ip++){
    if(pair[ip].mu>=nao)nao=pair[ip].mu+1;
    if(pair[ip].nu>=nao)nao=pair[ip].nu+1;
  }
  if(!radial||!t->exchange)covariant=0;
  for(int i=0;i<nao&&covariant;i++){
    int l=ao[i].ell;
    if(ao[i].atom<=0||l<0||l>3||ao[i].mag < -l||ao[i].mag>l||
       2*l>o->lmax||o->ft_nphi<=o->lmax+2*l)covariant=0;
  }
  t->covariant=!ft_agree(comm,!covariant);
  for(int ip=0;ip<np;ip++){
    int canonical=ip;
    if(t->exchange){int rev=ft_reverse_pair(np,pair,ip);if(rev<canonical)canonical=rev;}
    const CRPA_Pair *p=pair+canonical;CRPA_FTKey k={0};double pos[2][3];
    k.ip=ip;k.ao[0]=p->mu;k.ao[1]=p->nu;k.radius=p->radius;
    for(int j=0;j<2;j++)bad|=type(ctx,k.ao[j],k.sp+j,k.orb+j,k.ell+j,k.mul+j,k.mag+j);
    for(int j=0;j<3;j++){pos[0][j]=ao[p->mu].tau[j];pos[1][j]=ao[p->nu].tau[j]+p->shift[j];k.delta[j]=pos[1][j]-pos[0][j];}
    int swap=k.sp[0]>k.sp[1]||(k.sp[0]==k.sp[1]&&k.orb[0]>k.orb[1]);
    if(k.sp[0]==k.sp[1]&&k.orb[0]==k.orb[1])for(int j=0;j<3;j++)if(k.delta[j]!=0){swap=k.delta[j]<0;break;}
    if(swap){
      int v;
      #define FT_SWAP(f) v=k.f[0];k.f[0]=k.f[1];k.f[1]=v
      FT_SWAP(sp);FT_SWAP(orb);FT_SWAP(ao);FT_SWAP(ell);FT_SWAP(mul);FT_SWAP(mag);
      #undef FT_SWAP
      for(int j=0;j<3;j++){double z=pos[0][j];pos[0][j]=pos[1][j];pos[1][j]=z;k.delta[j]=-k.delta[j];}
    }
    int cen=ao[k.ao[0]].rc<=ao[k.ao[1]].rc?0:1;
    for(int j=0;j<3;j++){
      double c=t->covariant&&ao[k.ao[0]].rc==ao[k.ao[1]].rc?
        pos[0][j]+0.5*(pos[1][j]-pos[0][j]):pos[cen][j];
      t->center[3*(size_t)ip+j]=c+(canonical!=ip?pair[ip].shift[j]:0);
      for(int a=0;a<2;a++)k.offset[a][j]=c-pos[a][j];
    }
    key[ip]=k;
  }
  if(ft_agree(comm,bad))goto fail;
  qsort(key,(size_t)np,sizeof(*key),ft_keycmp);
  for(int i=0;i<np;i++){
    if(!i||ft_keycmp(key+i,key+i-1)){
      unique[t->nu]=key[i];
      int g=0;while(g<ngrid&&gr[g].radius!=key[i].radius)g++;
      if(g==ngrid)gr[ngrid++].radius=key[i].radius;
      radius_id[t->nu++]=g;
    }
    t->id[key[i].ip]=t->nu-1;
  }
  free(key);key=NULL;
  if(t->covariant){
    shell=malloc((size_t)t->nu*sizeof(*shell));shell_first=malloc(((size_t)t->nu+1)*sizeof(*shell_first));
    bad=!shell||!shell_first;
    if(ft_agree(comm,bad))goto fail;
    for(int i=0;i<t->nu;i++)shell[i]=(CRPA_ShellIndex){unique+i,i,norm(unique[i].delta)};
    qsort(shell,(size_t)t->nu,sizeof(*shell),shell_order);
    for(int i=0;i<t->nu;i++)if(!i||shell_compare(shell+i,shell+i-1))shell_first[nshell++]=i;
    shell_first[nshell]=t->nu;
    if(rank==root){printf("[cRPA] Covariant axial shell representatives: %d/%d products\n",nshell,t->nu);fflush(stdout);}
  }
  if((size_t)t->nk>SIZE_MAX/(size_t)t->nlm)bad=1;
  else{stride=(size_t)t->nk*t->nlm;if(stride>PTRDIFF_MAX/sizeof(double)/(size_t)t->nu)bad=1;else total=stride*t->nu;}
  if((size_t)nang>SIZE_MAX/sizeof(double)/(size_t)t->nlm||
     (size_t)nang>SIZE_MAX/sizeof(double)/(size_t)nrad||
     (size_t)nrad>SIZE_MAX/sizeof(double)/(size_t)t->nk/(size_t)(o->lmax+1))bad=1;
  if(ft_agree(comm,bad))goto fail;
  /* Only one shared table per node; global ranks write disjoint products.
     Node leaders combine the partial tables without rank-local replicas. */
  ft_mpi(comm,MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&t->node));
  ft_mpi(comm,MPI_Comm_rank(t->node,&t->node_rank));ft_mpi(comm,MPI_Comm_size(t->node,&localn));
  ft_mpi(comm,MPI_Comm_split(comm,t->node_rank==0?0:MPI_UNDEFINED,rank,&t->leaders));
  MPI_Aint bytes=(MPI_Aint)(total*sizeof(double)),got=0;int unit;void *base=NULL;
  if(rank==root){printf("[cRPA] Reciprocal multipoles: %d/%d unique products, Lmax=%d, K nodes=%d, %.3f GiB/node\n",
      t->nu,np,t->lmax,t->nk,(double)bytes/1073741824.0);fflush(stdout);}
  ft_mpi(comm,MPI_Win_allocate_shared(t->node_rank==0?bytes:0,sizeof(double),MPI_INFO_NULL,t->node,&base,&t->win));
  ft_mpi(comm,MPI_Win_shared_query(t->win,0,&got,&unit,&base));
  if(!base||got<bytes)MPI_Abort(comm,1);
  t->coef=base;ft_mpi(comm,MPI_Win_lock_all(0,t->win));
  size_t lo=total/localn*t->node_rank+(size_t)(t->node_rank<total%localn?t->node_rank:total%localn);
  size_t count=total/localn+(t->node_rank<total%localn);
  memset(t->coef+lo,0,count*sizeof(double));
  ft_mpi(comm,MPI_Win_sync(t->win));ft_mpi(comm,MPI_Barrier(t->node));ft_mpi(comm,MPI_Win_sync(t->win));
  xr=malloc((size_t)nrad*sizeof(double));wr=malloc((size_t)nrad*sizeof(double));
  xu=malloc((size_t)o->ft_nu*sizeof(double));wu=malloc((size_t)o->ft_nu*sizeof(double));
  directions=malloc((size_t)3*nang*sizeof(double));
  Y=malloc((size_t)nang*t->nlm*sizeof(double));WY=malloc((size_t)nang*t->nlm*sizeof(double));
  bad=!xr||!wr||!xu||!wu||!directions||!Y||!WY;
  if(!bad)bad=gauss(nrad,xr,wr)||gauss(o->ft_nu,xu,wu);
  if(ft_agree(comm,bad))goto fail;
  double pi2=2*acos(-1.0);
  for(int i=0;i<o->ft_nu;i++)for(int j=0;j<o->ft_nphi;j++){
    int ix=i*o->ft_nphi+j;double phi=pi2*(j+0.5)/o->ft_nphi,u=xu[i],s=sqrt(fmax(0,1-u*u)),h[289];
    directions[3*(size_t)ix]=s*cos(phi);directions[3*(size_t)ix+1]=s*sin(phi);directions[3*(size_t)ix+2]=u;
    ft_harmonics(o->lmax,u,phi,h);
    for(int a=0;a<t->nlm;a++){Y[ix+(size_t)a*nang]=h[a];WY[ix+(size_t)a*nang]=h[a]*wu[i]*pi2/o->ft_nphi;}
  }
  for(int g=0;g<ngrid;g++)bad|=ft_radius(gr+g,nrad,t->nk,t->lmax,t->dk,xr,wr);
  if(ft_agree(comm,bad))goto fail;
  #pragma omp parallel reduction(|:bad)
  {
    double *den=malloc((size_t)nang*nrad*sizeof(double)),*proj=malloc((size_t)nrad*t->nlm*sizeof(double));
    int failed=!den||!proj;
    if(t->covariant){
      #pragma omp for schedule(dynamic,1)
      for(int is=rank;is<nshell;is+=nrank){
        int first=shell_first[is],n=shell_first[is+1]-first;
        if(!failed)failed|=shell_group(shell+first,n,ao,nao,orbital,ctx,radial,
           gr+radius_id[shell[first].id],nrad,t->nk,t->lmax,nang,directions,Y,WY,den,proj,t->coef,stride);
      }
    }else{
      #pragma omp for schedule(dynamic,1)
      for(int iu=rank;iu<t->nu;iu+=nrank){
        if(!failed)failed|=ft_product(unique+iu,ao,orbital,ctx,radial,gr+radius_id[iu],nrad,t->nk,t->lmax,nang,directions,Y,WY,den,proj,t->coef+(size_t)iu*stride);
      }
    }
    bad|=failed;free(den);free(proj);
  }
  if(ft_agree(comm,bad))goto fail;
  ft_mpi(comm,MPI_Win_sync(t->win));ft_mpi(comm,MPI_Barrier(t->node));ft_mpi(comm,MPI_Win_sync(t->win));
  if(t->node_rank==0){
    for(size_t off=0;off<total;){int n=total-off>8388608?8388608:(int)(total-off);
      ft_mpi(comm,MPI_Allreduce(MPI_IN_PLACE,t->coef+off,n,MPI_DOUBLE,MPI_SUM,t->leaders));off+=n;}
    ft_mpi(comm,MPI_Win_sync(t->win));
  }
  ft_mpi(comm,MPI_Barrier(t->node));ft_mpi(comm,MPI_Win_sync(t->win));
  if(rank==root){printf("[cRPA] Reciprocal multipoles completed %.3f s\n",MPI_Wtime()-start);fflush(stdout);}
  *out=t;t=NULL;
fail:
  for(int g=0;g<ngrid;g++){free(gr[g].r);free(gr[g].H);}
  free(shell);free(shell_first);free(gr);free(radius_id);free(key);free(unique);free(xr);free(wr);free(xu);free(wu);free(directions);free(Y);free(WY);
  CRPA_ReciprocalFree(t);
  return *out==NULL;
#endif
}

int CRPA_ReciprocalList(const double a[3][3],const double b[3][3],
    const double qin[3],double cutoff_ry,int *ng,CRPA_ReciprocalG **out)
{
  double q[3],tmp[3],vol,pi2=2*acos(-1.0);int lo[3],hi[3],n=0,cap=0;
  CRPA_ReciprocalG *G=NULL;
  if(!ng||!out)return 1;*ng=0;*out=NULL;
  if(!a||!b||!qin||!isfinite(cutoff_ry)||cutoff_ry<=0)return 1;
  cross(a[1],a[2],tmp);vol=fabs(dot(a[0],tmp));
  if(!isfinite(vol)||vol<=0)return 1;
  for(int j=0;j<3;j++){
    if(!isfinite(qin[j]))return 1;
    q[j]=remainder(qin[j],1.0);
    if(integer_bounds(-q[j],sqrt(cutoff_ry)*norm(a[j])/pi2,lo+j,hi+j))return 1;
  }
  if(q[0]==0&&q[1]==0&&q[2]==0)return 1;
  for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++)for(int k=lo[2];k<=hi[2];k++){
    CRPA_ReciprocalG x;
    x.G[0]=i;x.G[1]=j;x.G[2]=k;
    for(int l=0;l<3;l++)x.K[l]=(i+q[0])*b[0][l]+(j+q[1])*b[1][l]+(k+q[2])*b[2][l];
    double k2=dot(x.K,x.K);
    if(k2>cutoff_ry)continue;
    if(!isfinite(k2)||k2<=0)goto fail;
    x.scale=sqrt(2*pi2/(vol*k2));
    if(n==cap){int c=cap?(cap>INT_MAX/2?INT_MAX:cap*2):256;
      if(c<=cap||(size_t)c>SIZE_MAX/sizeof(*G))goto fail;
      CRPA_ReciprocalG *v=realloc(G,(size_t)c*sizeof(*G));if(!v)goto fail;G=v;cap=c;}
    G[n++]=x;
  }
  if(!n)goto fail;*ng=n;*out=G;return 0;
fail:free(G);return 1;
}

/* Integer G correspondence, including the reciprocal shift of q. */
static int g_compare(const void *a,const void *b)
{
  const CRPA_ReciprocalG *x=a,*y=b;
  for(int l=0;l<3;l++)if(x->G[l]!=y->G[l])return x->G[l]<y->G[l]?-1:1;
  return 0;
}
int CRPA_GMap(const CRPA_SpatialOp *op,const double q[3],const double target[3],
    int ng,const CRPA_ReciprocalG *G,int nt,const CRPA_ReciprocalG *H,int *map)
{
  if(!op||ng!=nt||ng<=0||!G||!H||!map)return 1;
  int shift[3];
  for(int l=0;l<3;l++){
    double x=-remainder(target[l],1.0);
    for(int j=0;j<3;j++)x+=op->Q[l][j]*remainder(q[j],1.0);
    double y=round(x);
    if(!isfinite(x)||fabs(x-y)>1e-10||fabs(y)>INT_MAX)return 1;
    shift[l]=(int)y;
  }
  for(int i=0;i<ng;i++){
    CRPA_ReciprocalG key={0};
    for(int l=0;l<3;l++){
      long long x=shift[l];
      for(int j=0;j<3;j++)x+=(long long)op->Q[l][j]*G[i].G[j];
      if(x<INT_MIN||x>INT_MAX)return 1;
      key.G[l]=(int)x;
    }
    const CRPA_ReciprocalG *p=bsearch(&key,H,(size_t)nt,sizeof(*H),g_compare);
    if(!p)return 1;
    double scale=norm(G[i].K);
    for(int l=0;l<3;l++)if(fabs(dot(op->O[l],G[i].K)-p->K[l])>64*DBL_EPSILON*scale)return 1;
    if(fabs(G[i].scale-p->scale)>64*DBL_EPSILON*fmax(G[i].scale,p->scale))return 1;
    map[i]=(int)(p-H);
  }
  return 0;
}

/* Generate only caller-owned pair rows and G columns. 4-point Lagrange
   interpolation in |K|, with boundary stencils inside the table. */
/* F1 caches only exact local invariants. The cap bounds the phase
   scratch to 64 KiB per OpenMP worker, independently of pair count. */
enum { FT_CENTER_MAX=4096, FT_CENTER_HASH=8192 };
typedef struct {int begin,end;const double *coef;} CRPA_FTGroup;
struct CRPA_ReciprocalRows {
  const CRPA_ReciprocalTable *t;
  const int *rows;
  int nr,ngroup,ncenter;
  CRPA_FTGroup *groups;
  const double **centers;
  int *center_id; /* Indexed by sorted-row position. */
  CRPA_FTRow sorted[];
};

/* Compare the three stored Cartesian doubles bitwise, including signed
   zero. Never merge nearby centers, periodic images or nonfinite values. */
static size_t ft_center_hash(const double *center)
{
  const unsigned char *p=(const unsigned char*)center;
  uint64_t h=UINT64_C(14695981039346656037);
  for(size_t i=0;i<3*sizeof(double);i++){h^=p[i];h*=UINT64_C(1099511628211);}
  return (size_t)h&(FT_CENTER_HASH-1);
}
static void ft_center_plan(CRPA_ReciprocalRows *p)
{
  if(p->nr<2||(size_t)p->nr>SIZE_MAX/sizeof(int))return;
  int *slot=calloc(FT_CENTER_HASH,sizeof(*slot));
  int *ids=malloc((size_t)p->nr*sizeof(*ids));
  int cap=p->nr<FT_CENTER_MAX?p->nr:FT_CENTER_MAX,n=0;
  const double **centers=malloc((size_t)cap*sizeof(*centers));
  if(!slot||!ids||!centers)goto done;
  for(int i=0;i<p->nr;i++){
    const double *c=p->t->center+3*(size_t)p->rows[p->sorted[i].row];
    if(!isfinite(c[0])||!isfinite(c[1])||!isfinite(c[2]))goto done;
    size_t h=ft_center_hash(c);
    while(slot[h]&&memcmp(c,centers[slot[h]-1],3*sizeof(double)))
      h=(h+1)&(FT_CENTER_HASH-1);
    if(!slot[h]){
      if(n==cap)goto done;
      centers[n++]=c;slot[h]=n;
    }
    ids[i]=slot[h]-1;
  }
  if(n<p->nr){
    p->ncenter=n;p->centers=centers;p->center_id=ids;
    centers=NULL;ids=NULL;
  }
done:
  free(slot);free(ids);free(centers);
}

CRPA_ReciprocalRows *CRPA_ReciprocalRowsMake(const CRPA_ReciprocalTable *t,int np,int nr,const int *rows)
{
  if(!t||t->np!=np||nr<0||(!rows&&nr))return NULL;
  if((size_t)nr>(SIZE_MAX-sizeof(CRPA_ReciprocalRows))/sizeof(CRPA_FTRow))return NULL;
  CRPA_ReciprocalRows *p=malloc(sizeof(*p)+(size_t)nr*sizeof(*p->sorted));
  if(!p)return NULL;
  p->t=t;p->nr=nr;p->rows=rows;
  p->ngroup=p->ncenter=0;p->groups=NULL;p->centers=NULL;p->center_id=NULL;
  for(int i=0;i<nr;i++){
    if(rows[i]<0||rows[i]>=np){free(p);return NULL;}
    p->sorted[i]=(CRPA_FTRow){t->id[rows[i]],i};
  }
  qsort(p->sorted,(size_t)nr,sizeof(*p->sorted),ft_rowcmp);
  /* Keep the original sorted rows as a no-extra-workspace fallback. */
  for(int i=0;i<nr;i++)if(!i||p->sorted[i].id!=p->sorted[i-1].id)p->ngroup++;
  if(p->ngroup&&(size_t)p->ngroup<=SIZE_MAX/sizeof(*p->groups))
    p->groups=malloc((size_t)p->ngroup*sizeof(*p->groups));
  if(p->groups){
    int g=0;
    for(int i=0;i<nr;){
      int begin=i,id=p->sorted[i].id;
      while(i<nr&&p->sorted[i].id==id)i++;
      p->groups[g++]=(CRPA_FTGroup){begin,i,t->coef+(size_t)id*t->nlm*t->nk};
    }
  }
  ft_center_plan(p);
  return p;
}

void CRPA_ReciprocalRowsFree(CRPA_ReciprocalRows *plan)
{
  if(plan){free(plan->groups);free(plan->centers);free(plan->center_id);free(plan);}
}

/* Optional local metadata for the existing detailed H1 log. */
void CRPA_ReciprocalRowsStats(const CRPA_ReciprocalRows *p,int *nr,int *ngroup,int *ncenter)
{
  *nr=p?p->nr:0;*ngroup=p&&p->groups?p->ngroup:0;*ncenter=p?p->ncenter:0;
}

static inline dcomplex ft_group_value(const CRPA_ReciprocalTable *t,
    const double *z,int first,const double *h,const double *w,double scale,double pi)
{
  double fr=0,fi=0;
  for(int l=0;l<=t->lmax;l++){
    double v=0;
    for(int m=l*l;m<(l+1)*(l+1);m++){
      const double *p=z+(size_t)m*t->nk+first;
      v+=h[m]*(w[0]*p[0]+w[1]*p[1]+w[2]*p[2]+w[3]*p[3]);
    }
    /* conjugate(F): (+i)^L */
    if(l%4==0)fr+=v;else if(l%4==1)fi+=v;else if(l%4==2)fr-=v;else fi-=v;
  }
  fr*=4*pi*scale;fi*=4*pi*scale;
  return (dcomplex){fr,fi};
}

static int ft_fill_f1(const CRPA_ReciprocalRows *plan,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X)
{
  if(!plan||ng<0||ld<(plan->nr?plan->nr:1)||(!G&&ng)||!X)return 1;
  int nr=plan->nr;
  if(!nr||!ng)return 0;
  const CRPA_ReciprocalTable *t=plan->t;
  const int *rows=plan->rows;
  const CRPA_FTRow *r=plan->sorted;
  int bad=0;double pi=acos(-1.0);
  #pragma omp parallel for reduction(|:bad) schedule(static)
  for(int j=0;j<ng;j++){
    double K=norm(G[j].K),u=K?G[j].K[2]/K:1,h[289],w[4];
    double x=K/t->dk;
    if(!isfinite(x)||x<0||x>t->nk-1+1e-10){bad=1;continue;}
    int first=(int)floor(x)-1;if(first<0)first=0;if(first>t->nk-4)first=t->nk-4;
    for(int a=0;a<4;a++){w[a]=1;for(int b=0;b<4;b++)if(a!=b)w[a]*=(x-first-b)/(a-b);}
    ft_harmonics_impl(t->lmax,fmax(-1,fmin(1,u)),atan2(G[j].K[1],G[j].K[0]),h,t->harmonic_norm);
    dcomplex phase_cache[FT_CENTER_MAX];
    for(int c=0;c<plan->ncenter;c++){
      double phase=dot(G[j].K,plan->centers[c]);
      phase_cache[c]=(dcomplex){cos(phase),sin(phase)};
    }
    for(int i=0,g=0;i<nr;g++){
      int end;const double *coef;
      if(plan->groups){
        end=plan->groups[g].end;coef=plan->groups[g].coef;
      }else{
        int id=r[i].id;
        end=i+1;while(end<nr&&r[end].id==id)end++;
        coef=t->coef+(size_t)id*t->nlm*t->nk;
      }
      dcomplex f=ft_group_value(t,coef,first,h,w,G[j].scale,pi);
      for(;i<end;i++){
        int row=r[i].row;double cp,sp;
        if(plan->ncenter){dcomplex c=phase_cache[plan->center_id[i]];cp=c.r;sp=c.i;}
        else{
          double phase=dot(G[j].K,t->center+3*(size_t)rows[row]);
          cp=cos(phase);sp=sin(phase);
        }
        dcomplex z={f.r*cp-f.i*sp,f.r*sp+f.i*cp};
        if(!isfinite(z.r)||!isfinite(z.i))bad=1;
        X[row+(size_t)j*ld]=z;
      }
    }
  }
  return bad;
}

/* F2: group only columns with the same exact interpolation stencil.
   SIMD lanes are independent G columns; the l/m accumulation order is
   unchanged. ID chunks keep enough work available even with few G blocks. */
enum { FT_F2_WIDTH=4, FT_F2_ID_BLOCK=32, FT_F2_MAX_G=1024 };
#define FT_F2_SCRATCH_CAP ((size_t)8*1024*1024)
typedef struct {int first,col;double x,u;} CRPA_F2Key;
typedef struct {
  int first,n,col[FT_F2_WIDTH];
  double x[FT_F2_WIDTH],u[FT_F2_WIDTH],scale[FT_F2_WIDTH];
  union {double scalar[289];double lane[289][FT_F2_WIDTH];} h;
  union {double scalar[4];double lane[4][FT_F2_WIDTH];} w;
} CRPA_F2Block;

static int ft_f2_keycmp(const void *va,const void *vb)
{
  const CRPA_F2Key *a=va,*b=vb;
  if(a->first!=b->first)return (a->first>b->first)-(a->first<b->first);
  return (a->col>b->col)-(a->col<b->col);
}
static int ft_f2_width(const CRPA_F2Key *key,int ng,int i)
{
  int n=1;
  while(n<FT_F2_WIDTH&&n<ng-i&&key[i+n].first==key[i].first)n++;
  return n;
}

static void ft_f2_prepare(const CRPA_ReciprocalRows *plan,CRPA_F2Block *b,
    const CRPA_ReciprocalG *G,dcomplex *phase)
{
  const CRPA_ReciprocalTable *t=plan->t;
  for(int lane=0;lane<b->n;lane++){
    int j=b->col[lane];
    double w[4],h[289],x=b->x[lane],u=b->u[lane];
    for(int a=0;a<4;a++){w[a]=1;for(int k=0;k<4;k++)if(a!=k)w[a]*=(x-b->first-k)/(a-k);}
    ft_harmonics_impl(t->lmax,fmax(-1,fmin(1,u)),atan2(G[j].K[1],G[j].K[0]),h,t->harmonic_norm);
    if(b->n==1){
      memcpy(b->h.scalar,h,(size_t)t->nlm*sizeof(double));
      memcpy(b->w.scalar,w,sizeof(w));
    }else{
      for(int m=0;m<t->nlm;m++)b->h.lane[m][lane]=h[m];
      for(int a=0;a<4;a++)b->w.lane[a][lane]=w[a];
    }
    b->scale[lane]=G[j].scale;
    for(int c=0;c<plan->ncenter;c++){
      double angle=dot(G[j].K,plan->centers[c]);
      phase[(size_t)j*plan->ncenter+c]=(dcomplex){cos(angle),sin(angle)};
    }
  }
}

/* Four radial samples are read once per lm and broadcast to independent
   FP64 lanes. Partial blocks have zero-initialized unused lanes; they are
   never scattered. Singleton blocks retain the scalar F1 multipole sum. */
static inline void ft_f2_values(const CRPA_ReciprocalTable *t,
    const CRPA_F2Block *b,const double *coef,double pi,dcomplex f[FT_F2_WIDTH])
{
  if(b->n==1){
    f[0]=ft_group_value(t,coef,b->first,b->h.scalar,b->w.scalar,b->scale[0],pi);
    return;
  }
  double fr[FT_F2_WIDTH]={0},fi[FT_F2_WIDTH]={0};
  for(int l=0;l<=t->lmax;l++){
    double v[FT_F2_WIDTH]={0};
    for(int m=l*l;m<(l+1)*(l+1);m++){
      const double *p=coef+(size_t)m*t->nk+b->first;
      const double p0=p[0],p1=p[1],p2=p[2],p3=p[3];
      #pragma omp simd
      for(int lane=0;lane<FT_F2_WIDTH;lane++)
        v[lane]+=b->h.lane[m][lane]*(b->w.lane[0][lane]*p0+
          b->w.lane[1][lane]*p1+b->w.lane[2][lane]*p2+b->w.lane[3][lane]*p3);
    }
    /* conjugate(F): (+i)^L, same l order as F1. */
    #pragma omp simd
    for(int lane=0;lane<FT_F2_WIDTH;lane++){
      if(l%4==0)fr[lane]+=v[lane];else if(l%4==1)fi[lane]+=v[lane];
      else if(l%4==2)fr[lane]-=v[lane];else fi[lane]-=v[lane];
    }
  }
  #pragma omp simd
  for(int lane=0;lane<FT_F2_WIDTH;lane++){
    fr[lane]*=4*pi*b->scale[lane];fi[lane]*=4*pi*b->scale[lane];
  }
  for(int lane=0;lane<b->n;lane++)f[lane]=(dcomplex){fr[lane],fi[lane]};
}

/* Return -1 only for a safe F1 fallback, before any output is written.
   Invalid interpolation coordinates remain errors, not approximations.
   All temporary storage is local to this call; the plan is read-only. */
static int ft_fill_f2(const CRPA_ReciprocalRows *plan,int ng,
    const CRPA_ReciprocalG *G,int ld,dcomplex *X,CRPA_F2Stats *stats)
{
  if(!plan->groups||plan->ngroup<FT_F2_ID_BLOCK||ng<2||ng>FT_F2_MAX_G)return -1;
  const CRPA_ReciprocalTable *t=plan->t;
  const size_t key_bytes=(size_t)ng*sizeof(CRPA_F2Key);
  CRPA_F2Key *key=malloc(key_bytes);
  if(!key)return -1;
  for(int j=0;j<ng;j++){
    double K=norm(G[j].K),x=K/t->dk,u=K?G[j].K[2]/K:1;
    if(!isfinite(x)||x<0||x>t->nk-1+1e-10){free(key);return 1;}
    int first=(int)floor(x)-1;if(first<0)first=0;if(first>t->nk-4)first=t->nk-4;
    key[j]=(CRPA_F2Key){first,j,x,u};
  }
  qsort(key,(size_t)ng,sizeof(*key),ft_f2_keycmp);
  int nb=0,shared=0,max_width=1;
  for(int i=0;i<ng;){
    int n=ft_f2_width(key,ng,i);nb++;i+=n;
    if(n>1)shared+=n;
    if(n>max_width)max_width=n;
  }
  if(!shared){free(key);return -1;}
  /* ng and ncenter have explicit small bounds, so these products fit. */
  size_t block_bytes=(size_t)nb*sizeof(CRPA_F2Block);
  size_t phase_bytes=(size_t)ng*plan->ncenter*sizeof(dcomplex);
  size_t bytes=key_bytes+block_bytes+phase_bytes;
  if(bytes>FT_F2_SCRATCH_CAP){free(key);return -1;}
  CRPA_F2Block *block=calloc((size_t)nb,sizeof(*block));
  dcomplex *phase=phase_bytes?malloc(phase_bytes):NULL;
  if(!block||(phase_bytes&&!phase)){free(key);free(block);free(phase);return -1;}
  for(int i=0,ib=0;i<ng;ib++){
    CRPA_F2Block *b=block+ib;
    b->first=key[i].first;b->n=ft_f2_width(key,ng,i);
    for(int lane=0;lane<b->n;lane++,i++){
      b->col[lane]=key[i].col;b->x[lane]=key[i].x;b->u[lane]=key[i].u;
    }
  }
  free(key);
  if(stats){
    stats->f2_calls++;stats->f2_columns+=ng;stats->f2_blocks+=nb;
    stats->shared_columns+=shared;
    if(max_width>stats->max_width)stats->max_width=max_width;
    if(bytes>stats->scratch_peak_bytes)stats->scratch_peak_bytes=bytes;
  }
  int bad=0,nchunk=(plan->ngroup-1)/FT_F2_ID_BLOCK+1;
  const double pi=acos(-1.0);
  /* Each ID chunk owns disjoint sorted rows for every local G column.
     The first loop's implicit barrier publishes packed weights and phases. */
  #pragma omp parallel reduction(|:bad)
  {
    #pragma omp for schedule(static)
    for(int ib=0;ib<nb;ib++)ft_f2_prepare(plan,block+ib,G,phase);
    #pragma omp for schedule(static)
    for(int chunk=0;chunk<nchunk;chunk++){
      int begin=chunk*FT_F2_ID_BLOCK,remain=plan->ngroup-begin;
      int end=begin+(remain<FT_F2_ID_BLOCK?remain:FT_F2_ID_BLOCK);
      for(int ib=0;ib<nb;ib++){
        const CRPA_F2Block *b=block+ib;
        for(int g=begin;g<end;g++){
          const CRPA_FTGroup *group=plan->groups+g;
          dcomplex f[FT_F2_WIDTH];
          ft_f2_values(t,b,group->coef,pi,f);
          for(int lane=0;lane<b->n;lane++){
            int j=b->col[lane];
            dcomplex *col=X+(size_t)j*ld;
            for(int i=group->begin;i<group->end;i++){
              int row=plan->sorted[i].row;double cp,sp;
              if(plan->ncenter){
                dcomplex c=phase[(size_t)j*plan->ncenter+plan->center_id[i]];
                cp=c.r;sp=c.i;
              }else{
                double angle=dot(G[j].K,t->center+3*(size_t)plan->rows[row]);
                cp=cos(angle);sp=sin(angle);
              }
              dcomplex z={f[lane].r*cp-f[lane].i*sp,f[lane].r*sp+f[lane].i*cp};
              if(!isfinite(z.r)||!isfinite(z.i))bad=1;
              col[row]=z;
            }
          }
        }
      }
    }
  }
  free(block);free(phase);
  return bad;
}

int CRPA_ReciprocalFillPreparedStats(const CRPA_ReciprocalRows *plan,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X,CRPA_F2Stats *stats)
{
  if(!plan||ng<0||ld<(plan->nr?plan->nr:1)||(!G&&ng)||!X)return 1;
  if(!plan->nr||!ng)return 0;
  if(stats){stats->calls++;stats->columns+=ng;}
  int status=ft_fill_f2(plan,ng,G,ld,X,stats);
  if(status>=0)return status;
  if(stats)stats->fallback_calls++;
  return ft_fill_f1(plan,ng,G,ld,X);
}

int CRPA_ReciprocalFillPrepared(const CRPA_ReciprocalRows *plan,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X)
{
  return CRPA_ReciprocalFillPreparedStats(plan,ng,G,ld,X,NULL);
}

int CRPA_ReciprocalFill(const CRPA_ReciprocalTable *t,int np,int nr,const int *rows,
    int ng,const CRPA_ReciprocalG *G,int ld,dcomplex *X)
{
  if(!t||t->np!=np||nr<0||ng<0||ld<(nr?nr:1)||(!rows&&nr)||(!G&&ng)||!X)return 1;
  if(!nr||!ng)return 0;
  CRPA_ReciprocalRows *plan=CRPA_ReciprocalRowsMake(t,np,nr,rows);
  if(!plan)return 1;
  int bad=CRPA_ReciprocalFillPrepared(plan,ng,G,ld,X);
  CRPA_ReciprocalRowsFree(plan);
  return bad;
}

/* Finite-system Coulomb matrix: positive quadrature of
   (2 pi)^-3 * 4 pi * dK dOmega * F_I^* F_J.
   The spherical Jacobian cancels K^-2; no cell volume or G=0 deletion.
   Reuse the radial multipole table and bounded form-factor tiles. */
int CRPA_IsolatedCoulomb(MPI_Comm comm,int root,int np,const CRPA_ReciprocalTable *table,
    const CRPA_EwaldOptions *o,dcomplex *v)
{
  enum { TILE=64 };
  int rank,nr,bad=0,all=0,n=0;
  double *x=NULL,*w=NULL,*u=NULL,*wu=NULL;
  int *rows=NULL;
  dcomplex *local=NULL,*X=NULL;
  CRPA_ReciprocalRows *plan=NULL;
  CRPA_ReciprocalG G[TILE];
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=!table||!o||np<=0||root<0||root>=nr||(rank==root&&!v)||
      (long long)np*np>INT_MAX/2;
  if(!bad)bad=o->nrad<2||o->npolar<2||o->nazimuth<4||o->nazimuth%2||
      !isfinite(o->cutoff_ry)||o->cutoff_ry<=0||
      (size_t)np>SIZE_MAX/TILE/sizeof(dcomplex);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  size_t count=(size_t)np*np;
  local=calloc(count,sizeof(*local));X=malloc((size_t)np*TILE*sizeof(*X));
  x=malloc((size_t)o->nrad*sizeof(*x));w=malloc((size_t)o->nrad*sizeof(*w));
  u=malloc((size_t)o->npolar*sizeof(*u));wu=malloc((size_t)o->npolar*sizeof(*wu));
  rows=malloc((size_t)np*sizeof(*rows));
  bad=!local||!X||!x||!w||!u||!wu||!rows;
  if(!bad){
    for(int i=0;i<np;i++)rows[i]=i;
    plan=CRPA_ReciprocalRowsMake(table,np,np,rows);
    bad=!plan||gauss(o->nrad,x,w)||gauss(o->npolar,u,wu);
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){bad=1;goto done;}
  const double pi=acos(-1.0),kmax=sqrt(o->cutoff_ry);
  const double dphi=2*pi/o->nazimuth;
  for(long long ir=rank;ir<o->nrad&&!bad;ir+=nr){
    double k=0.5*kmax*(1+x[ir]),wr=0.5*kmax*w[ir];
    for(int iu=0;iu<o->npolar&&!bad;iu++){
      double st=sqrt(fmax(0,1-u[iu]*u[iu]));
      for(int ip=0;ip<o->nazimuth;ip++){
        double ph=(ip+0.5)*dphi;
        G[n]=(CRPA_ReciprocalG){{k*st*cos(ph),k*st*sin(ph),k*u[iu]},
             sqrt(wr*wu[iu]*dphi/(2*pi*pi)),{0,0,0}};
        if(++n==TILE){
          bad=CRPA_ReciprocalFillPrepared(plan,n,G,np,X);
          if(bad)break;
          add_long(np,n,X,local);n=0;
        }
      }
    }
  }
  if(!bad&&n){
    bad=CRPA_ReciprocalFillPrepared(plan,n,G,np,X);
    if(!bad)add_long(np,n,X,local);
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){bad=1;goto done;}
  if(MPI_Reduce(local,v,2*(int)count,MPI_DOUBLE,MPI_SUM,root,comm)!=MPI_SUCCESS){bad=1;goto done;}
  if(rank==root){
    /* The basis products are real; inversion-symmetric quadrature
       gives a real Hermitian Coulomb matrix. */
    for(int j=0;j<np;j++)for(int i=0;i<=j;i++){
      dcomplex z=v[i+(size_t)j*np];
      if(!isfinite(z.r)||!isfinite(z.i))bad=1;
      v[i+(size_t)j*np]=(dcomplex){z.r,0};
      v[j+(size_t)i*np]=(dcomplex){z.r,0};
    }
    printf("[cRPA] Isolated Coulomb: %d products, Kmax=%.9g bohr^-1, quadrature=%d %d %d\n",
           np,kmax,o->nrad,o->npolar,o->nazimuth);fflush(stdout);
  }
done:
  CRPA_ReciprocalRowsFree(plan);
  free(local);free(X);free(x);free(w);free(u);free(wu);free(rows);
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}
