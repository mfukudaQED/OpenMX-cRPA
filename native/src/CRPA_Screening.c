#include "CRPA_Native.h"
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zheev,ZHEEV)(char*,char*,int*,dcomplex*,int*,double*,dcomplex*,int*,double*,int*);

/* Return L with v=L^H L, preserving all positive modes above cutoff. */
int CRPA_Factor(int np,const dcomplex *v,double cutoff,int *na,dcomplex **L)
{
  int i,j,n,info,lwork=-1;
  double scale=0.0,*eval=NULL,*rw=NULL;
  dcomplex query,*work=NULL,*u=NULL,*l=NULL;
  char job='V',lower='L';
  size_t n2;
  if(!na||!L||!v||np<=0||np>INT_MAX/3||!isfinite(cutoff)||cutoff<0)return 1;
  *na=0;*L=NULL;
  if((size_t)np>SIZE_MAX/(size_t)np/sizeof(*u))return 1;
  n2=(size_t)np*np;
  u=malloc(n2*sizeof(*u));eval=malloc((size_t)np*sizeof(*eval));
  rw=malloc((size_t)(3*np)*sizeof(*rw));
  if(!u||!eval||!rw)goto fail;
  for(j=0;j<np;j++)for(i=0;i<np;i++){
    dcomplex z=v[i+(size_t)j*np];
    if(!isfinite(z.r)||!isfinite(z.i))goto fail;
    scale=fmax(scale,hypot(z.r,z.i));
  }
  if(scale==0.0)goto fail;
  for(j=0;j<np;j++)for(i=j;i<np;i++){
    dcomplex x=v[i+(size_t)j*np],y=v[j+(size_t)i*np];
    if(hypot(x.r-y.r,x.i+y.i)>1e-10*scale)goto fail;
  }
  memcpy(u,v,n2*sizeof(*u));
  F77_NAME(zheev,ZHEEV)(&job,&lower,&np,u,&np,eval,&query,&lwork,rw,&info);
  if(info||!isfinite(query.r)||query.r<1||query.r>INT_MAX)goto fail;
  lwork=(int)ceil(query.r);
  work=malloc((size_t)lwork*sizeof(*work));if(!work)goto fail;
  F77_NAME(zheev,ZHEEV)(&job,&lower,&np,u,&np,eval,work,&lwork,rw,&info);
  if(info||!isfinite(eval[0])||!isfinite(eval[np-1])||eval[np-1]<=0||
     eval[0]<-1e-10*eval[np-1])goto fail;
  for(i=0;i<np;i++)if(eval[i]>cutoff && eval[i]>0.0)break;
  n=np-i;if(n<=0)goto fail;
  l=malloc((size_t)n*np*sizeof(*l));if(!l)goto fail;
  for(j=0;j<np;j++)for(int a=0;a<n;a++){
    dcomplex z=u[j+(size_t)(i+a)*np];
    double s=sqrt(eval[i+a]);
    l[a+(size_t)j*n].r=s*z.r;
    l[a+(size_t)j*n].i=-s*z.i;
  }
  free(u);free(eval);free(rw);free(work);
  *na=n;*L=l;return 0;
fail:
  free(u);free(eval);free(rw);free(work);free(l);return 1;
}

static int agreed(MPI_Comm comm,int bad)
{
  int all;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

int CRPA_RunQ(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
              const int *kq,const CRPA_Pair *pair,const dcomplex *v,
              double cutoff,dcomplex *bare,dcomplex *screened)
{
  int rank,nr,bad=0;
  dcomplex *L=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(opt.root<0||opt.root>=nr||opt.np<=0||opt.chol_trace_tol!=0||sizeof(dcomplex)!=2*sizeof(double))return 1;
  if(rank==opt.root)bad=CRPA_Factor(opt.np,v,cutoff,&opt.na,&L);
  if(agreed(comm,bad)){free(L);return 1;}
  if(MPI_Bcast(&opt.na,1,MPI_INT,opt.root,comm)!=MPI_SUCCESS){free(L);return 1;}
  if(opt.na<=0||(long long)opt.na*opt.np>INT_MAX/2){free(L);return 1;}
  if(rank!=opt.root)L=malloc((size_t)opt.na*opt.np*sizeof(*L));
  if(agreed(comm,L==NULL)){free(L);return 1;}
  if(MPI_Bcast(L,2*opt.na*opt.np,MPI_DOUBLE,opt.root,comm)!=MPI_SUCCESS){free(L);return 1;}
  /* Rank is discovered here, so a caller cannot size a P buffer safely. */
  opt.response=NULL;
  bad=CRPA_Response(comm,&opt,state,kq,pair,L,bare,screened);
  free(L);return bad;
}
