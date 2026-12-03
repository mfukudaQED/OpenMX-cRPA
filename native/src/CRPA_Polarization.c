#include "CRPA_Dist_Internal.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>

#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zgemm,ZGEMM)(char*,char*,int*,int*,int*,dcomplex*,const dcomplex*,int*,const dcomplex*,int*,dcomplex*,dcomplex*,int*);
extern void F77_NAME(zgesv,ZGESV)(int*,int*,dcomplex*,int*,int*,dcomplex*,int*,int*);
extern void F77_NAME(zpotrf,ZPOTRF)(char*,int*,dcomplex*,int*,int*);
extern void F77_NAME(zpotrs,ZPOTRS)(char*,int*,int*,dcomplex*,int*,dcomplex*,int*,int*);

static int agreed(MPI_Comm comm,int bad)
{
  int all;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

static void gemm(char ta,char tb,int m,int n,int k,const dcomplex *a,int lda,
                 const dcomplex *b,int ldb,double beta,dcomplex *c)
{
  dcomplex one={1,0},be={beta,0};
  F77_NAME(zgemm,ZGEMM)(&ta,&tb,&m,&n,&k,&one,a,&lda,b,&ldb,&be,c,&m);
}

int CRPA_TransitionWeight(const CRPA_Options *o,const CRPA_State *l,const CRPA_State *r,
                  int n,int m,dcomplex *w)
{
  double de=l->E[n]-r->E[m],df=l->f[n]-r->f[m],x=de+o->z.r,y=o->z.i;
  double factor=2*l->weight;
  w->r=w->i=0;
  if(o->constrained==1)factor*=1-l->d[n]*r->d[m];
  else if(o->constrained==2)factor*=l->d[n]*r->d[m];
  if(factor==0)return 0;
  /* Exact finite-temperature divided difference for nearby levels.
     f_l-f_r = -2 sinh(de/(2 kBT)) sqrt(f_l(1-f_l) f_r(1-f_r)).
     Derivatives retain the occupied-tail information even if f rounds
     to one. This assumes the two states share the same Fermi function. */
  if(o->kbt>0){
    double t=de/o->kbt;
    if(fabs(t)<=1.0){
      double h=0.5*t,sinhc;
      if(fabs(h)<1e-4){double h2=h*h;sinhc=1+h2*(1.0/6+h2/120);}
      else sinhc=sinh(h)/h;
      double slope=-(sqrt(-l->df[n])*sqrt(-r->df[m]))*sinhc;
      if(!isfinite(slope))return 1;
      if(o->z.r==0&&o->z.i==0){
        w->r=factor*slope;
        return !isfinite(w->r);
      }
      /* Exactly degenerate transitions vanish at nonzero frequency. */
      df=de*slope;
    }else if(l->f[n]>=0.5&&r->f[m]>=0.5){
      /* Difference of holes, retaining the exponentially small tails. */
      df=o->kbt*((-r->df[m])/r->f[m])-o->kbt*((-l->df[n])/l->f[n]);
    }
  }
  if(o->z.r==0&&o->z.i==0&&de==0)return df!=0;
  if(df==0)return 0;
  double scale=hypot(x,y);
  if(!isfinite(scale)||scale==0)return 1;
  w->r=(factor*df/scale)*(x/scale);
  w->i=-(factor*df/scale)*(y/scale);
  return !isfinite(w->r)||!isfinite(w->i);
}

int CRPA_ValidateResponse(const CRPA_Options *o,const CRPA_State *s,const int *kq,
                    const CRPA_Pair *p)
{
  int i,k;
  double w=0,ev=-INFINITY,ec=INFINITY;
  int nocc0=-1;
  if(!s||!kq||!p||o->nk<=0||o->np<=0||o->na<=0||o->nw<=0||
     o->nw>46340||o->block<=0||o->kbt<0||!isfinite(o->kbt)||
     !isfinite(o->z.r)||!isfinite(o->z.i)||o->z.i<0||
     (o->constrained<0||o->constrained>2))return 1;
  int nao=s[0].nao,nb=s[0].nb;
  if(nao<=0||nb<=0||(long long)nb*nb>INT_MAX)return 1;
  for(i=0;i<o->np;i++)
    if(p[i].mu<0||p[i].mu>=nao||p[i].nu<0||p[i].nu>=nao)return 1;
  for(k=0;k<o->nk;k++){
    if(kq[k]<0||kq[k]>=o->nk||s[k].nao!=nao||s[k].nb!=nb||s[k].nw!=o->nw||
       !s[k].E||!s[k].f||!s[k].C||!s[k].A||
       (o->kbt>0&&!s[k].df)||(o->constrained&&!s[k].d)||
       !isfinite(s[k].weight)||s[k].weight<0)return 1;
    /* F1 requires a complete uniform mesh. */
    if(fabs(s[k].weight-1.0/o->nk)>1e-12)return 1;
    w+=s[k].weight;
    for(i=0;i<3;i++)if(!isfinite(s[k].k[i]))return 1;
    int nocc=0;
    for(i=0;i<nb;i++){
      double e=s[k].E[i],f=s[k].f[i];
      if(!isfinite(e)||!isfinite(f)||f<0||f>1||
         (o->kbt>0&&(!isfinite(s[k].df[i])||s[k].df[i]>0))||
         (o->constrained&&(!isfinite(s[k].d[i])||s[k].d[i]<0||s[k].d[i]>1)))return 1;
      if(o->kbt==0&&o->z.r==0&&o->z.i==0){
        if(f==1){ev=fmax(ev,e);nocc++;}
        else if(f==0)ec=fmin(ec,e);
        else return 1;
      }
    }
    if(o->kbt==0&&o->z.r==0&&o->z.i==0){
      if(nocc0<0)nocc0=nocc;
      else if(nocc!=nocc0)return 1;
    }
  }
  if(o->kbt==0&&o->z.r==0&&o->z.i==0&&(!isfinite(ec)||!isfinite(ev)||!(ec>ev)))return 1;
  return fabs(w-1)>1e-9;
}

static int fits(int m,int n)
{
  return m>0&&n>0&&(size_t)m<=SIZE_MAX/(size_t)n/sizeof(dcomplex);
}

static int finite_matrix(const dcomplex *a,size_t n)
{
  for(size_t i=0;i<n;i++)if(!isfinite(a[i].r)||!isfinite(a[i].i))return 0;
  return 1;
}

int CRPA_ResponseBatch(MPI_Comm comm,const CRPA_Options *o,
                  const CRPA_State *state,const int *kq,
                  const CRPA_Pair *pair,const dcomplex *L,
                  int nfreq,const dcomplex *frequency,
                  dcomplex *bare,dcomplex *screened)
{
  int rank,nr,bad=0,na,np,nf,nt,info=0;
  dcomplex *P=NULL,*F=NULL,*FH=NULL,*M=NULL,*MH=NULL,*MW=NULL,*X=NULL;
  int *piv=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(!o)return 1;
  bad=!L||o->root<0||o->root>=nr||nfreq<=0||!frequency||o->chol_trace_tol!=0||
      sizeof(dcomplex)!=2*sizeof(double);
  if(!bad)for(int iw=0;iw<nfreq;iw++){
    CRPA_Options oz=*o;oz.z=frequency[iw];
    if(CRPA_ValidateResponse(&oz,state,kq,pair)){bad=1;break;}
  }
  if(rank==o->root&&(!bare||!screened))bad=1;
  if(agreed(comm,bad))return 1;
  na=o->na;np=o->np;nf=o->nw*o->nw;nt=o->block;
  int nb=state[0].nb;
  if(nt>nb*nb)nt=nb*nb;
  bad=!fits(na,na)||!fits(np,nf)||!fits(na,nf)||!fits(np,nt)||!fits(na,nt)||
      !fits(nf,nf)||(long long)na*na>INT_MAX/2||(long long)na*nf>INT_MAX/2||
      (size_t)nfreq>SIZE_MAX/(size_t)na/(size_t)na/sizeof(*P)||
      (size_t)nfreq>SIZE_MAX/(size_t)nf/(size_t)nf/sizeof(*bare);
  if(agreed(comm,bad))return 1;
  P=calloc((size_t)nfreq*na*na,sizeof(*P));F=calloc((size_t)np*nf,sizeof(*F));
  FH=malloc((size_t)na*nf*sizeof(*FH));M=malloc((size_t)np*nt*sizeof(*M));
  MH=malloc((size_t)na*nt*sizeof(*MH));MW=malloc((size_t)na*nt*sizeof(*MW));
  bad=!P||!F||!FH||!M||!MH||!MW;
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int k=rank;k<o->nk&&!bad;){
    const CRPA_State *l=state+k,*r=state+kq[k];
    if(CRPA_FormFactor(np,pair,l,r,F)){bad=1;break;}
    for(int first=0;first<nb*nb;){
      int count=nb*nb-first;if(count>nt)count=nt;
      if(CRPA_Vertex(np,pair,l,r,first,count,M)){bad=1;break;}
      gemm('N','N',na,count,np,L,na,M,np,0,MH);
      for(int iw=0;iw<nfreq;iw++){
        CRPA_Options oz=*o;oz.z=frequency[iw];
        #pragma omp parallel for reduction(|:bad) schedule(static)
        for(int t=0;t<count;t++){
          int n=(first+t)/nb,m=(first+t)%nb;
          dcomplex a;
          if(CRPA_TransitionWeight(&oz,l,r,n,m,&a)){bad=1;a.r=a.i=0;}
          for(int i=0;i<na;i++){
            size_t ix=i+(size_t)t*na;dcomplex z=MH[ix];
            MW[ix].r=a.r*z.r-a.i*z.i;MW[ix].i=a.r*z.i+a.i*z.r;
          }
        }
        if(bad)break;
        gemm('N','C',na,na,count,MW,na,MH,na,1,P+(size_t)iw*na*na);
      }
      if(bad)break;
      first+=count;
    }
    if(o->nk-k<=nr)break;
    k+=nr;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  gemm('N','N',na,nf,np,L,na,F,np,0,FH);
  bad=!finite_matrix(P,(size_t)nfreq*na*na)||!finite_matrix(FH,(size_t)na*nf);
  if(agreed(comm,bad)){bad=1;goto done;}
  if(o->solver_block>0){
    bad=CRPA_SolveDistributed(comm,o,nfreq,frequency,P,FH,bare,screened);
    goto done;
  }
  for(int iw=0;iw<nfreq;iw++){
    dcomplex *pi=P+(size_t)iw*na*na;
    if(MPI_Reduce(rank==o->root?MPI_IN_PLACE:pi,rank==o->root?pi:NULL,
                   2*na*na,MPI_DOUBLE,MPI_SUM,o->root,comm)!=MPI_SUCCESS)bad=1;
  }
  if(MPI_Reduce(rank==o->root?MPI_IN_PLACE:FH,rank==o->root?FH:NULL,
                 2*na*nf,MPI_DOUBLE,MPI_SUM,o->root,comm)!=MPI_SUCCESS)bad=1;
  if(agreed(comm,bad)){bad=1;goto done;}
  if(rank==o->root){
    X=malloc((size_t)na*nf*sizeof(*X));piv=malloc((size_t)na*sizeof(*piv));
    if(!X||!piv){bad=1;goto root_done;}
    for(int iw=0;iw<nfreq;iw++){
      dcomplex *pi=P+(size_t)iw*na*na;
      dcomplex *bv=bare+(size_t)iw*nf*nf,*wv=screened+(size_t)iw*nf*nf;
      memcpy(X,FH,(size_t)na*nf*sizeof(*X));
      if(o->response)memcpy(o->response+(size_t)iw*na*na,pi,(size_t)na*na*sizeof(*pi));
      for(int j=0;j<na;j++)for(int i=0;i<na;i++){
        size_t ix=i+(size_t)j*na;
        pi[ix].r=(i==j?1.0:0.0)-pi[ix].r;pi[ix].i=-pi[ix].i;
      }
      if(frequency[iw].r==0&&frequency[iw].i==0){
        char lower='L';
        F77_NAME(zpotrf,ZPOTRF)(&lower,&na,pi,&na,&info);
        if(!info)F77_NAME(zpotrs,ZPOTRS)(&lower,&na,&nf,pi,&na,X,&na,&info);
      }else F77_NAME(zgesv,ZGESV)(&na,&nf,pi,&na,piv,X,&na,&info);
      if(info){bad=1;goto root_done;}
      gemm('C','N',nf,nf,na,FH,na,FH,na,0,bv);
      gemm('C','N',nf,nf,na,FH,na,X,na,0,wv);
      if(!finite_matrix(bv,(size_t)nf*nf)||!finite_matrix(wv,(size_t)nf*nf)){bad=1;goto root_done;}
    }
  }
root_done:
  bad=agreed(comm,bad);
done:
  free(P);free(F);free(FH);free(M);free(MH);free(MW);free(X);free(piv);
  return bad;
}

int CRPA_Response(MPI_Comm comm,const CRPA_Options *o,
                  const CRPA_State *state,const int *kq,
                  const CRPA_Pair *pair,const dcomplex *L,
                  dcomplex *bare,dcomplex *screened)
{
  if(!o)return 1;
  return CRPA_ResponseBatch(comm,o,state,kq,pair,L,1,&o->z,bare,screened);
}
