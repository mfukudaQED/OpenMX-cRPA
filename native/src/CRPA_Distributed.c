#include "CRPA_Native.h"
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#ifdef CRPA_SCALAPACK
#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern int Csys2blacs_handle(MPI_Comm);
extern void Cfree_blacs_system_handle(int);
extern void Cblacs_gridinit(int*,char*,int,int);
extern void Cblacs_gridinfo(int,int*,int*,int*,int*);
extern void Cblacs_gridexit(int);
extern int F77_NAME(numroc,NUMROC)(int*,int*,int*,int*,int*);
extern void F77_NAME(descinit,DESCINIT)(int*,int*,int*,int*,int*,int*,int*,int*,int*,int*);
extern void F77_NAME(pzpotrf,PZPOTRF)(char*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(pzpotrs,PZPOTRS)(char*,int*,int*,dcomplex*,int*,int*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(pzgesv,PZGESV)(int*,int*,dcomplex*,int*,int*,int*,int*,dcomplex*,int*,int*,int*,int*);
extern void F77_NAME(zgemm,ZGEMM)(char*,char*,int*,int*,int*,dcomplex*,const dcomplex*,int*,const dcomplex*,int*,dcomplex*,dcomplex*,int*);

static int agreed(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

static int global_index(int i,int b,int p,int np)
{
  return (int)(((long long)(i/b)*np+p)*b+i%b);
}

static int num_local(int n,int b,int p,int np)
{
  int zero=0;
  return F77_NAME(numroc,NUMROC)(&n,&b,&p,&zero,&np);
}

static void gram(int n,int nf,const dcomplex *F,const dcomplex *X,dcomplex *v)
{
  char c='C',t='N';dcomplex one={1,0},zero={0,0};
  F77_NAME(zgemm,ZGEMM)(&c,&t,&nf,&nf,&n,&one,F,&n,X,&n,&zero,v,&nf);
}

/* Group-local 2D block-cyclic solve. The initial transition accumulator
   still holds a full partial P on each rank. Transfer only one owner's
   local matrix at a time; do not gather a full dielectric matrix on root. */
int CRPA_SolveDistributed(MPI_Comm comm,const CRPA_Options *o,
                  int nfreq,const dcomplex *frequency,const dcomplex *P,
                  dcomplex *FH,dcomplex *bare,dcomplex *screened)
{
  int rank,nr,pr,pc,ir,ic,handle=-1,ctxt=-1,bad=0,info=0;
  const CRPA_OutputSelection *sel=o->output;
  int na=o->na,nf=sel?sel->ncol:o->nw*o->nw,b=o->solver_block,one=1,zero=0;
  size_t output=sel?(size_t)sel->count:(size_t)nf*nf;
  int mr,mc,xc,ld,da[9],dx[9],*piv=NULL;
  size_t maxbuf=0,nfh=(size_t)na*nf;
  dcomplex *pack=NULL,*a=NULL,*x=NULL,*fullx=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=b<=0||na<=0||nf<=0||nfreq<=0||!P||!FH||!frequency||o->response||
      (sel&&(sel->count<=0||!sel->entry||sel->rotations||sel->rotation_stride))||
      o->root<0||o->root>=nr||(rank==o->root&&(!bare||!screened))||
      (long long)na*na>INT_MAX/2||(long long)na*nf>INT_MAX/2;
  if(agreed(comm,bad))return 1;
  pc=(int)sqrt((double)nr);while(nr%pc)pc--;pr=nr/pc;
  /* Square blocks; avoid empty process rows when feasible. */
  if(b>na)b=na;
  handle=Csys2blacs_handle(comm);ctxt=handle;
  Cblacs_gridinit(&ctxt,"Row",pr,pc);
  Cblacs_gridinfo(ctxt,&pr,&pc,&ir,&ic);
  bad=pr<=0||pc<=0||ir<0||ic<0||rank!=ir*pc+ic;
  if(agreed(comm,bad)){bad=1;goto done;}
  mr=num_local(na,b,ir,pr);mc=num_local(na,b,ic,pc);
  xc=num_local(nf,b,ic,pc);ld=mr>0?mr:1;
  F77_NAME(descinit,DESCINIT)(da,&na,&na,&b,&b,&zero,&zero,&ctxt,&ld,&info);
  if(info)bad=1;
  F77_NAME(descinit,DESCINIT)(dx,&na,&nf,&b,&b,&zero,&zero,&ctxt,&ld,&info);
  if(info)bad=1;
  for(int r=0;r<nr;r++){
    size_t n=(size_t)num_local(na,b,r/pc,pr)*num_local(na,b,r%pc,pc);
    if(n>maxbuf)maxbuf=n;
  }
  if(mr>INT_MAX-b)bad=1;
  if(!bad){
    pack=malloc((maxbuf?maxbuf:1)*sizeof(*pack));
    a=malloc((size_t)ld*(mc?mc:1)*sizeof(*a));
    x=malloc((size_t)ld*(xc?xc:1)*sizeof(*x));
    fullx=malloc(nfh*sizeof(*fullx));
    piv=malloc((size_t)(mr+b)*sizeof(*piv));
    bad=!pack||!a||!x||!fullx||!piv;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  if(MPI_Allreduce(MPI_IN_PLACE,FH,(int)(2*nfh),MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)bad=1;
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int iw=0;iw<nfreq;iw++){
    const dcomplex *pi=P+(size_t)iw*na*na;
    for(int r=0;r<nr;r++){
      int rr=r/pc,cc=r%pc,m=num_local(na,b,rr,pr),n=num_local(na,b,cc,pc);
      size_t count=(size_t)m*n;
      if(!count)continue;
      #pragma omp parallel for schedule(static)
      for(int j=0;j<n;j++){
        int gj=global_index(j,b,cc,pc);
        for(int i=0;i<m;i++){
          int gi=global_index(i,b,rr,pr);
          dcomplex z=pi[gi+(size_t)gj*na];
          pack[i+(size_t)j*m]=z;
        }
      }
      if(MPI_Reduce(pack,r==rank?a:NULL,(int)(2*count),MPI_DOUBLE,MPI_SUM,r,comm)!=MPI_SUCCESS)bad=1;
    }
    if(agreed(comm,bad)){bad=1;goto done;}
    #pragma omp parallel for schedule(static)
    for(int j=0;j<mc;j++){
      int gj=global_index(j,b,ic,pc);
      for(int i=0;i<mr;i++){
        int gi=global_index(i,b,ir,pr);
        dcomplex *v=a+i+(size_t)j*ld;
        v->r=(gi==gj?1.0:0.0)-v->r;v->i=-v->i;
      }
    }
    #pragma omp parallel for schedule(static)
    for(int j=0;j<xc;j++){
      int gj=global_index(j,b,ic,pc);
      for(int i=0;i<mr;i++){
        int gi=global_index(i,b,ir,pr);
        x[i+(size_t)j*ld]=FH[gi+(size_t)gj*na];
      }
    }
    if(frequency[iw].r==0&&frequency[iw].i==0){
      char lower='L';
      F77_NAME(pzpotrf,PZPOTRF)(&lower,&na,a,&one,&one,da,&info);
      if(agreed(comm,info!=0)){bad=1;goto done;}
      F77_NAME(pzpotrs,PZPOTRS)(&lower,&na,&nf,a,&one,&one,da,x,&one,&one,dx,&info);
    }else{
      F77_NAME(pzgesv,PZGESV)(&na,&nf,a,&one,&one,da,piv,x,&one,&one,dx,&info);
    }
    if(agreed(comm,info!=0)){bad=1;goto done;}
    /* Only the target right-hand sides are assembled on root. */
    memset(fullx,0,nfh*sizeof(*fullx));
    #pragma omp parallel for reduction(|:bad) schedule(static)
    for(int j=0;j<xc;j++){
      int gj=global_index(j,b,ic,pc);
      for(int i=0;i<mr;i++){
        int gi=global_index(i,b,ir,pr);
        dcomplex z=x[i+(size_t)j*ld];
        if(!isfinite(z.r)||!isfinite(z.i))bad=1;
        fullx[gi+(size_t)gj*na]=z;
      }
    }
    if(agreed(comm,bad)){bad=1;goto done;}
    if(MPI_Reduce(rank==o->root?MPI_IN_PLACE:fullx,rank==o->root?fullx:NULL,
                  (int)(2*nfh),MPI_DOUBLE,MPI_SUM,o->root,comm)!=MPI_SUCCESS)bad=1;
    if(rank==o->root&&!bad){
      dcomplex *bv=bare+(size_t)iw*output,*wv=screened+(size_t)iw*output;
      if(sel)bad=CRPA_SelectedGram(na,sel,FH,FH,bv)||CRPA_SelectedGram(na,sel,FH,fullx,wv);
      else{
        gram(na,nf,FH,FH,bv);gram(na,nf,FH,fullx,wv);
        for(size_t i=0;i<output;i++)
          if(!isfinite(bv[i].r)||!isfinite(bv[i].i)||!isfinite(wv[i].r)||!isfinite(wv[i].i))bad=1;
      }
    }
    if(agreed(comm,bad)){bad=1;goto done;}
  }
done:
  free(pack);free(a);free(x);free(fullx);free(piv);
  if(ctxt>=0)Cblacs_gridexit(ctxt);
  if(handle>=0)Cfree_blacs_system_handle(handle);
  return bad;
}
#else
int CRPA_SolveDistributed(MPI_Comm comm,const CRPA_Options *o,
                  int nfreq,const dcomplex *frequency,const dcomplex *P,
                  dcomplex *FH,dcomplex *bare,dcomplex *screened)
{
  (void)comm;(void)o;(void)nfreq;(void)frequency;(void)P;
  (void)FH;(void)bare;(void)screened;
  return 1;
}
#endif
