#include "CRPA_Native.h"
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zgemm,ZGEMM)(char*,char*,int*,int*,int*,dcomplex*,const dcomplex*,int*,const dcomplex*,int*,dcomplex*,dcomplex*,int*);

static int fits(int n,int m)
{
  return n>0&&m>0&&(size_t)n<=SIZE_MAX/(size_t)m/sizeof(dcomplex);
}

static void gemm(char ta,int m,int n,int k,const dcomplex *a,int lda,
                 const dcomplex *b,int ldb,dcomplex *c)
{
  char tb='N';dcomplex one={1,0},zero={0,0};
  F77_NAME(zgemm,ZGEMM)(&ta,&tb,&m,&n,&k,&one,a,&lda,b,&ldb,&zero,c,&m);
}

int CRPA_MixCWF(int nao,int nb,int nw,const dcomplex *C,const dcomplex *U,dcomplex *A)
{
  if(!C||!U||!A||nw>nb||!fits(nao,nb)||!fits(nb,nw)||!fits(nao,nw))return 1;
  gemm('N',nao,nw,nb,C,nao,U,nb,A);
  for(size_t i=0;i<(size_t)nao*nw;i++)if(!isfinite(A[i].r)||!isfinite(A[i].i))return 1;
  return 0;
}

int CRPA_TargetWeights(int nao,int nb,int nw,const dcomplex *S,
                      const dcomplex *C,const dcomplex *A,double tol,double *d)
{
  dcomplex *SA=NULL,*D=NULL,*gram=NULL;
  int bad=0;
  if(!S||!C||!A||!d||nw>nb||!fits(nao,nao)||!fits(nao,nb)||
     !fits(nao,nw)||!fits(nb,nw)||!fits(nw,nw)||!isfinite(tol)||tol<=0)return 1;
  SA=malloc((size_t)nao*nw*sizeof(*SA));
  D=malloc((size_t)nb*nw*sizeof(*D));
  gram=malloc((size_t)nw*nw*sizeof(*gram));
  if(!SA||!D||!gram){bad=1;goto done;}
  gemm('N',nao,nw,nao,S,nao,A,nao,SA);
  gemm('C',nw,nw,nao,A,nao,SA,nao,gram);
  for(int j=0;j<nw;j++)for(int i=0;i<nw;i++){
    dcomplex z=gram[i+(size_t)j*nw];
    if(!isfinite(z.r)||!isfinite(z.i)||hypot(z.r-(i==j),z.i)>tol){bad=1;goto done;}
  }
  gemm('C',nb,nw,nao,C,nao,SA,nao,D);
  for(int i=0;i<nb;i++){
    double x=0;
    for(int a=0;a<nw;a++){
      dcomplex z=D[i+(size_t)a*nb];x+=z.r*z.r+z.i*z.i;
    }
    if(!isfinite(x)||x>1+tol){bad=1;goto done;}
    d[i]=fmin(1,x);
  }
done:
  free(SA);free(D);free(gram);return bad;
}
