#include "CRPA_Native.h"
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include <stdio.h>

static int agreed(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

/* Integrate the already selected Gamma-cell quadrature, with its
   consistent electronic states at each node. No automatic prescription
   for node placement, optical limits, or metallic extrapolation. */
int CRPA_GammaCell(MPI_Comm comm,CRPA_Options opt,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nn,const CRPA_GammaNode *node,double cell_weight,
              int nR,const int (*R)[3],CRPA_Orbital orbital,void *ctx,
              const CRPA_EwaldOptions *ewald,double cutoff,int nfreq,
              const dcomplex *frequency,dcomplex *bare,dcomplex *screened)
{
  int rank,nr,bad=0;
  size_t n4,nqout,nout;
  double weight=0,comp=0;
  dcomplex *qb=NULL,*qs=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=opt.root<0||opt.root>=nr||opt.nw<=0||opt.nw>46340||
      nn<=0||!node||nR<=0||!R||nfreq<=0||!frequency||
      nao<=0||!ao||!a||!b||!orbital||!ewald||
      !isfinite(cell_weight)||cell_weight<=0||cell_weight>1||
      (rank==opt.root&&(!bare||!screened));
  if(agreed(comm,bad))return 1;
  n4=CRPA_OutputCount(&opt);
  if(!n4||n4>SIZE_MAX/(size_t)nfreq/(size_t)nR/sizeof(dcomplex))return 1;
  nqout=n4*(size_t)nfreq;nout=nqout*(size_t)nR;
  for(int j=0;j<nn;j++){
    const CRPA_GammaNode *t=node+j;
    if(!t->state||!t->kq||t->nk<=0||!isfinite(t->weight)||t->weight<=0)bad=1;
    for(int l=0;l<3;l++)if(!isfinite(t->q[l]))bad=1;
    if(!bad&&remainder(t->q[0],1.0)==0&&remainder(t->q[1],1.0)==0&&
             remainder(t->q[2],1.0)==0)bad=1;
    /* Compensated sum of normalized BZ quadrature weights. */
    double y=t->weight-comp,s=weight+y;
    comp=(s-weight)-y;weight=s;
  }
  if(!isfinite(weight)||fabs(weight-cell_weight)>1e-12*cell_weight)bad=1;
  if(agreed(comm,bad))return 1;
  if(rank==opt.root){
    qb=malloc(nqout*sizeof(*qb));qs=malloc(nqout*sizeof(*qs));
    bad=!qb||!qs;
    if(!bad){memset(bare,0,nout*sizeof(*bare));memset(screened,0,nout*sizeof(*screened));}
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  opt.response=NULL;
  for(int j=0;j<nn;j++){
    const CRPA_GammaNode *t=node+j;
    opt.nk=t->nk;
    bad=CRPA_Main(comm,opt,t->state,t->kq,ao,nao,a,b,t->q,orbital,ctx,ewald,
                  cutoff,nfreq,frequency,qb,qs);
    if(rank==opt.root&&!bad)
      for(int ir=0;ir<nR;ir++)for(int iw=0;iw<nfreq;iw++){
        size_t off=(size_t)ir*nqout+(size_t)iw*n4,io=(size_t)iw*n4;
        bad|=CRPA_AccumulateOutputR(&opt,t->weight,t->q,R[ir],qb+io,bare+off);
        bad|=CRPA_AccumulateOutputR(&opt,t->weight,t->q,R[ir],qs+io,screened+off);
      }
    if(agreed(comm,bad)){bad=1;goto done;}
  }
  if(rank==opt.root)for(size_t i=0;i<nout;i++)
    if(!isfinite(bare[i].r)||!isfinite(bare[i].i)||
       !isfinite(screened[i].r)||!isfinite(screened[i].i))bad=1;
  bad=agreed(comm,bad);
done:
  free(qb);free(qs);
  return bad;
}


static int gcd_positive(int a,int b)
{
  while(b){int t=a%b;a=b;b=t;}
  return a;
}

int CRPA_GammaPlanA(const int kdims[3],const int qdims[3],
                   const int split[3],CRPA_GammaPlan *plan)
{
  CRPA_GammaPlan p={0};
  if(!kdims||!qdims||!split||!plan)return 1;
  p.nk=p.naux=p.nq=p.nn=1;
  for(int l=0;l<3;l++){
    int k=kdims[l],q=qdims[l],m=split[l];
    if(k<=0||q<=0||m<=0||m%2||k%q||
       (long long)q*m>INT_MAX/2)return 1;
    int den=2*q*m;
    long long aux=(long long)(k/gcd_positive(k,den))*den;
    if(aux>INT_MAX||p.nk>INT_MAX/k||p.nq>INT_MAX/q||
       p.nn>INT_MAX/m||p.naux>INT_MAX/aux)return 1;
    p.kdims[l]=k;p.qdims[l]=q;p.split[l]=m;p.auxdims[l]=(int)aux;
    p.nk*=k;p.nq*=q;p.nn*=m;p.naux*=(int)aux;
  }
  *plan=p;return 0;
}

static void tensor_index(int ik,const int d[3],int j[3])
{
  j[2]=ik%d[2];ik/=d[2];
  j[1]=ik%d[1];j[0]=ik/d[1];
}

/* Check the actual ordering and geometry used by the integer shifts.
   No reconstruction/interpolation of electronic states is permitted. */
static int mesh_matches(const CRPA_State *s,const int dims[3],int nk,
                        int nao,int nb,int nw)
{
  if(!s)return 1;
  for(int k=0;k<nk;k++){
    int j[3];tensor_index(k,dims,j);
    if(s[k].nao!=nao||s[k].nb!=nb||s[k].nw!=nw||s[k].nspinor!=s[0].nspinor||s[k].collinear!=s[0].collinear||
       !isfinite(s[k].weight)||fabs(s[k].weight-1.0/nk)>1e-12)return 1;
    for(int l=0;l<3;l++){
      double x=s[k].k[l]-s[0].k[l]-(double)j[l]/dims[l];
      if(!isfinite(x)||fabs(remainder(x,1.0))>1e-10)return 1;
    }
  }
  return 0;
}

int CRPA_BZGammaA(MPI_Comm comm,CRPA_Options opt,const CRPA_GammaPlan *plan,
              const CRPA_State *main,const CRPA_State *aux,int aux_nk,
              const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
              int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
              CRPA_Orbital orbital,void *ctx,const CRPA_EwaldOptions *ewald,
              double cutoff,int nfreq,const dcomplex *frequency,
              dcomplex *bare,dcomplex *screened)
{
  CRPA_GammaPlan p;
  int rank,nr,bad=0,(*steps)[3]=NULL,capacity;
  double *weight=NULL;
  dcomplex *gb=NULL,*gs=NULL;
  size_t nout,n4;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=!plan||!main||!aux||!ao||nao<=0||!a||!b||!R||nR<=0||
      !orbital||!ewald||!frequency||nfreq<=0||
      opt.root<0||opt.root>=nr||opt.nw<=0||opt.nw>46340||
      ngroups<=0||ngroups>nr||(rank==opt.root&&(!bare||!screened));
  if(!bad)bad=CRPA_GammaPlanA(plan->kdims,plan->qdims,plan->split,&p);
  if(!bad){
    bad=opt.nk!=p.nk||aux_nk!=p.naux||plan->nk!=p.nk||
        plan->naux!=p.naux||plan->nq!=p.nq||plan->nn!=p.nn||main[0].nb<=0||main[0].nspinor!=aux[0].nspinor||main[0].collinear!=aux[0].collinear;
    for(int l=0;l<3;l++)if(plan->auxdims[l]!=p.auxdims[l])bad=1;
  }
  if(!bad)bad=mesh_matches(main,p.kdims,p.nk,nao,main[0].nb,opt.nw)||
              mesh_matches(aux,p.auxdims,p.naux,nao,main[0].nb,opt.nw);
  if(!bad)for(int l=0;l<3;l++){
    /* Main points are a subset of the auxiliary mesh, modulo G. */
    double x=remainder(main[0].k[l]-aux[0].k[l],1.0)*p.auxdims[l];
    if(!isfinite(x)||fabs(remainder(x,1.0))/p.auxdims[l]>1e-10)bad=1;
  }
  if(agreed(comm,bad))return 1;
  n4=CRPA_OutputCount(&opt);
  if(!n4||n4>SIZE_MAX/(size_t)nfreq/(size_t)nR/sizeof(dcomplex))return 1;
  nout=n4*(size_t)nfreq*nR;
  capacity=p.nq-1>p.nn?p.nq-1:p.nn;
  if((size_t)capacity>SIZE_MAX/sizeof(*steps)||
     (size_t)capacity>SIZE_MAX/sizeof(*weight))return 1;
  steps=malloc((size_t)capacity*sizeof(*steps));
  weight=malloc((size_t)capacity*sizeof(*weight));
  bad=!steps||!weight;
  if(rank==opt.root&&p.nq>1){
    gb=malloc(nout*sizeof(*gb));gs=malloc(nout*sizeof(*gs));
    bad|=!gb||!gs;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  if(main[0].nspinor&&p.nq==1&&opt.symmetry!=CRPA_SYMMETRY_NONE&&opt.symmetry!=CRPA_SYMMETRY_AUTO){
    if(rank==opt.root)fprintf(stderr,"CRPA: S1a/b explicit spinor symmetry requires non-Gamma q points\n");
    bad=1;goto done;
  }
  if(p.nq>1){
    /* The centered main grid covers every non-Gamma cell exactly once. */
    for(int iq=1;iq<p.nq;iq++){
      int j[3];tensor_index(iq,p.qdims,j);
      for(int l=0;l<3;l++){
        int k=j[l]>p.qdims[l]/2?j[l]-p.qdims[l]:j[l];
        steps[iq-1][l]=k*(p.kdims[l]/p.qdims[l]);
      }
      weight[iq-1]=1.0/p.nq;
    }
    int groups=ngroups<p.nq-1?ngroups:p.nq-1;
    CRPA_Options primary_opt=opt;primary_opt.coeff_panels=NULL;
    bad=CRPA_MeshGridQ(comm,primary_opt,main,p.kdims,ao,nao,a,b,p.nq-1,
         (const int (*)[3])steps,weight,nR,R,groups,cache_bytes,orbital,ctx,
         ewald,cutoff,nfreq,frequency,bare,screened);
    if(agreed(comm,bad)){bad=1;goto done;}
  }
  /* Midpoint numerator is odd on every axis. Use integer shifts on
     the common refined k mesh: q=(2j+1-m)/(2 N m). */
  for(int iq=0;iq<p.nn;iq++){
    int j[3];tensor_index(iq,p.split,j);
    for(int l=0;l<3;l++){
      int den=2*p.qdims[l]*p.split[l];
      steps[iq][l]=(2*j[l]+1-p.split[l])*(p.auxdims[l]/den);
    }
    weight[iq]=1.0/p.nq/p.nn;
  }
  opt.nk=p.naux;
  /* S1a/b reduces finite q only. Keep every Gamma subcell node. */
  if(main[0].nspinor){
    if(rank==opt.root&&opt.symmetry!=CRPA_SYMMETRY_NONE)
      printf("[cRPA] Spinor Gamma subcell: full quadrature (S1c deferred)\n");
    opt.symmetry=CRPA_SYMMETRY_NONE;
  }
  int groups=ngroups<p.nn?ngroups:p.nn;
  bad=CRPA_MeshGridQ(comm,opt,aux,p.auxdims,ao,nao,a,b,p.nn,
        (const int (*)[3])steps,weight,nR,R,groups,cache_bytes,orbital,ctx,
        ewald,cutoff,nfreq,frequency,p.nq>1?gb:bare,p.nq>1?gs:screened);
  if(agreed(comm,bad)){bad=1;goto done;}
  if(rank==opt.root){
    #pragma omp parallel for reduction(|:bad) schedule(static)
    for(size_t i=0;i<nout;i++){
      if(p.nq>1){
        bare[i].r+=gb[i].r;bare[i].i+=gb[i].i;
        screened[i].r+=gs[i].r;screened[i].i+=gs[i].i;
      }
      if(!isfinite(bare[i].r)||!isfinite(bare[i].i)||
         !isfinite(screened[i].r)||!isfinite(screened[i].i))bad=1;
    }
  }
  bad=agreed(comm,bad);
done:
  free(steps);free(weight);free(gb);free(gs);
  return bad;
}
