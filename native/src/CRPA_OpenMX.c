/* Compile this bridge only inside an OpenMX source build with
   -DCRPA_OPENMX. The upstream caller is not yet modified. */
#include "CRPA_CWF_Capture.h"
#include "CRPA_OpenMXDriver.h"
#include "CRPA_Dist_Internal.h"
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <string.h>

#ifdef CRPA_OPENMX
typedef struct {
  int wan,ready;
  double xyz[3];
} CRPA_OrbitalCache;
typedef struct {
  int nao,max_no,nthreads;
  int *GA_AN,*orb;
  double *chi;
  CRPA_OrbitalCache *cache;
} CRPA_OpenMXContext;

static double CRPA_OpenMX_Orbital(void *ctx,int ao,const double xyz[3])
{
  CRPA_OpenMXContext *c=ctx;
  int wan,n,tid=omp_get_thread_num();
  CRPA_OrbitalCache *cache;
  double *Chi;
  if(!c||ao<0||ao>=c->nao)return NAN;
  wan=WhatSpecies[c->GA_AN[ao]];
  n=Spe_Total_NO[wan];
  if(n<=0||c->orb[ao]<0||c->orb[ao]>=n)return NAN;
  if(tid<0||tid>=c->nthreads||n>c->max_no)return NAN;
  Chi=c->chi+(size_t)tid*c->max_no;cache=c->cache+tid;
  /* Reuse the full species orbital vector for identical coordinates.
     Scratch and cache are thread private; no interpolation is changed. */
  if(!cache->ready||cache->wan!=wan||
     cache->xyz[0]!=xyz[0]||cache->xyz[1]!=xyz[1]||cache->xyz[2]!=xyz[2]){
    Get_Orbitals(wan,xyz[0],xyz[1],xyz[2],Chi);
    cache->wan=wan;cache->ready=1;
    for(int l=0;l<3;l++)cache->xyz[l]=xyz[l];
  }
  return Chi[c->orb[ao]];
}

/* Map the native angular ordering onto the real harmonics used by the
   product expansion. Higher angular momentum falls back to Get_Orbitals. */
static int crpa_ao_type(void *ctx,int ao,int *sp,int *orb,int *ell,int *mul,int *mag)
{
  CRPA_OpenMXContext *c=ctx;
  if(!c||ao<0||ao>=c->nao)return 1;
  *sp=WhatSpecies[c->GA_AN[ao]];*orb=c->orb[ao];
  int i=*orb;
  static const int m[4][7]={{0},{1,-1,0},{0,2,-2,1,-1},{0,1,-1,2,-2,3,-3}};
  for(int l=0;l<=Spe_MaxL_Basis[*sp];l++)
    for(int r=0;r<Spe_Num_Basis[*sp][l];r++){
      if(i<2*l+1){*ell=l;*mul=r;*mag=l<=3?m[l][i]:INT_MAX;return 0;}
      i-=2*l+1;
    }
  return 1;
}
static double crpa_radial(void *ctx,int ao,double r)
{
  int sp,orb,l,mul,m;
  if(crpa_ao_type(ctx,ao,&sp,&orb,&l,&mul,&m))return NAN;
  if(r>Spe_Atom_Cut1[sp])return 0;
  return RadialF(sp,l,mul,r);
}

typedef struct {int min,max;double mu;} CRPA_PolyWindow;
static double crpa_poly_weight(void *ctx,int band,double e)
{
  const CRPA_PolyWindow *w=ctx;
  if(band+1<w->min||band+1>w->max)return 0;
  return weight_CWF2(e,w->mu,CWF_disentangling_Erange[1],CWF_disentangling_Erange[2],
        CWF_disentangling_Erange[0],CWF_disentangling_Erange[3]);
}
void CRPA_DriverCovariant(CRPA_Production *run,const int *MP,const int *order_GA,
    int nHS,const double *H1,const double *S1,int poly_min,int poly_max)
{
  MPI_Comm comm=mpi_comm_level1;
  int rank,bad=0,all=0,idx=0,n=run->nao,nw=run->nw;
  double a[3][3],b[3][3];
  MPI_Comm_rank(comm,&rank);
  const CRPA_RunInput *in=&CRPA_OpenMXInput;
  bad=run->completed!=1||run->active!=-1||!run->primary.finished||run->nb!=n||
      n<=0||nw<=0||nw>n||nHS<=0||!MP||!order_GA||!H1||!S1||
      CWF_Guiding_Orbital!=2||CWF_WindowF_switch!=0||!QAO_coes||
      poly_min<1||poly_max<poly_min||poly_max>n||!in->ewald.reciprocal||
      in->ewald.reciprocal_cholesky||in->solver_block<=0;
  for(int iw=0;iw<in->nfreq;iw++)if(in->frequency[iw].r!=0||in->frequency[iw].i!=0)bad=1;
  if(!bad&&(size_t)n>SIZE_MAX/(size_t)nw/sizeof(dcomplex))bad=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)
    CRPA_DriverAbort("covariant mode requires full-band scalar AO/Poly CWF and static reciprocal direct");
  CRPA_AO *ao=calloc((size_t)n,sizeof(*ao));
  dcomplex *guide=calloc((size_t)n*nw,sizeof(*guide));
  CRPA_HSElement *hs=malloc((size_t)nHS*sizeof(*hs));
  CRPA_OpenMXContext c={0};c.nao=n;c.GA_AN=calloc((size_t)n,sizeof(*c.GA_AN));
  c.orb=malloc((size_t)n*sizeof(*c.orb));
  bad=!ao||!guide||!hs||!c.GA_AN||!c.orb;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)
    CRPA_DriverAbort("covariant AO/HS allocation failed");
  for(int ga=1;ga<=atomnum&&!bad;ga++){
    int wan=WhatSpecies[ga],na=Spe_Total_CNO[wan],ng=CWF_Num_predefined[wan],base=MP[ga]-1;
    if(base<0||na<=0||base>n-na||ng<0||idx>nw-ng){bad=1;break;}
    for(int j=0;j<na;j++){
      int k=base+j;
      if(c.GA_AN[k]){bad=1;break;}
      c.GA_AN[k]=ga;c.orb[k]=j;
      ao[k].rc=Spe_Atom_Cut1[wan];ao[k].atom=ga;ao[k].guides=ng;
      bad|=crpa_ao_type(&c,k,&ao[k].species,&ao[k].orb,&ao[k].ell,&ao[k].radial,&ao[k].mag);
      for(int l=0;l<3;l++)ao[k].tau[l]=Gxyz[ga][l+1];
      for(int w=0;w<ng;w++)guide[k+(size_t)(idx+w)*n].r=QAO_coes[0][ga][na*w+j];
    }
    idx+=ng;
  }
  if(idx!=nw)bad=1;
  for(int i=0;i<n;i++)if(!c.GA_AN[i])bad=1;
  idx=0;
  for(int an=1;an<=atomnum&&!bad;an++){
    int ga=order_GA[an];
    if(ga<1||ga>atomnum){bad=1;break;}
    int na=Spe_Total_CNO[WhatSpecies[ga]];
    for(int h=0;h<=FNAN[ga]&&!bad;h++){
      int gb=natn[ga][h],rn=ncn[ga][h],nb=Spe_Total_CNO[WhatSpecies[gb]];
      for(int i=0;i<na&&!bad;i++)for(int j=0;j<nb;j++){
        if(idx>=nHS){bad=1;break;}
        CRPA_HSElement *x=hs+idx;
        x->mu=MP[ga]-1+i;x->nu=MP[gb]-1+j;
        for(int l=0;l<3;l++)x->R[l]=atv_ijk[rn][l+1];
        x->h=H1[idx];x->s=S1[idx];idx++;
      }
    }
  }
  if(idx!=nHS)bad=1;
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){a[i][j]=tv[i+1][j+1];b[i][j]=rtv[i+1][j+1];}
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)
    CRPA_DriverAbort("covariant AO/guide/HS indexing failed");
  /* Preserve the ordinary CWF output; reuse the same converged mu and beta. */
  double charge0=0;
  for(int k=0;k<run->primary.nk;k++)for(int i=0;i<n;i++)
    charge0+=2*run->primary.state[k].weight*run->primary.state[k].f[i];
  double mu=run->primary.mu,beta=1.0/run->primary.kbt;
  CRPA_PolyWindow window={poly_min,poly_max,mu};
  CRPA_CaptureFree(&run->primary);
  run->completed=0;
  if(CRPA_CovariantMesh(comm,Host_ID,n,nw,run->plan.kdims,run->origin[0],ao,a,b,nHS,hs,guide,
      in->ewald.ft_nphi,mu,beta,crpa_poly_weight,&window,0,&run->primary))
    CRPA_DriverAbort("primary covariant H/S, guide or symmetry multiplet unsupported");
  run->completed=1;
  double charge=0;
  for(int k=0;k<run->primary.nk;k++)for(int i=0;i<n;i++)
    charge+=2*run->primary.state[k].weight*run->primary.state[k].f[i];
  if(rank==Host_ID){printf("[cRPA] Covariant primary charge %.12g; original %.12g; delta %.6g at fixed mu\n",
       charge,charge0,charge-charge0);fflush(stdout);}
  if(CRPA_CovariantMesh(comm,Host_ID,n,nw,run->plan.auxdims,run->origin[1],ao,a,b,nHS,hs,guide,
      in->ewald.ft_nphi,mu,beta,crpa_poly_weight,&window,in->distribute_aux_c,&run->auxiliary))
    CRPA_DriverAbort("auxiliary covariant H/S, guide or symmetry multiplet unsupported");
  run->completed=2;
  free(ao);free(guide);free(hs);free(c.GA_AN);free(c.orb);
}

/* For exact (to roundoff) degenerate blocks, diagonalize the target
   projector in the KS basis. Full molecular C is square, so obtain the
   captured polar factor from C Q = A, without changing upstream CWFs. */
#ifndef F77_NAME
#define F77_NAME(l,u) l##_
#endif
extern void F77_NAME(zgesv,ZGESV)(int*,int*,dcomplex*,int*,int*,dcomplex*,int*,int*);
extern void F77_NAME(zheev,ZHEEV)(char*,char*,int*,dcomplex*,int*,double*,dcomplex*,int*,double*,int*);
static int molecular_block_end(const CRPA_State *s,int start)
{
  int limit=s->collinear&&start<s->nb/2?s->nb/2:s->nb;
  int end=start+1;
  double e=s->E[start],tol=64*DBL_EPSILON*fmax(1.0,fabs(e));
  while(end<limit&&fabs(s->E[end]-e)<=tol)end++;
  return end;
}
static int molecular_rotate(MPI_Comm comm,int root,CRPA_State *s,double mu,double beta,
             dcomplex **owned_c,double **owned_scalars)
{
  int rank,bad=0,all=0,n=s->nb,nw=s->nw,blocks=0;
  MPI_Comm_rank(comm,&rank);
  for(int i=0;i<n;){int j=molecular_block_end(s,i);if(j-i>1)blocks++;i=j;}
  if(!blocks)return 0;
  if((long long)n*n>INT_MAX/2||!s->C||!s->A||!s->d||!s->df||
     n!=(s->nspinor?s->nao*2:s->nao))return 1;
  dcomplex *C=malloc((size_t)n*n*sizeof(*C));
  double *sc=malloc((size_t)4*n*sizeof(*sc));
  bad=!C||!sc;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){
    free(C);free(sc);return 1;
  }
  if(rank==root){
    dcomplex *lu=malloc((size_t)n*n*sizeof(*lu)),*Q=malloc((size_t)n*nw*sizeof(*Q));
    int *ip=malloc((size_t)n*sizeof(*ip)),info=0;
    bad=!lu||!Q||!ip;
    if(!bad){
      memcpy(lu,s->C,(size_t)n*n*sizeof(*lu));
      memcpy(C,s->C,(size_t)n*n*sizeof(*C));
      memcpy(Q,s->A,(size_t)n*nw*sizeof(*Q));
      memcpy(sc,s->E,(size_t)n*sizeof(double));
      memcpy(sc+n,s->f,(size_t)n*sizeof(double));
      memcpy(sc+2*n,s->df,(size_t)n*sizeof(double));
      memcpy(sc+3*n,s->d,(size_t)n*sizeof(double));
      F77_NAME(zgesv,ZGESV)(&n,&nw,lu,&n,ip,Q,&n,&info);
      bad=info!=0;
    }
    /* Catch a failed or ill-conditioned reconstruction before rotating. */
    for(int i=0;i<n&&!bad;i++){
      double d=0;
      for(int a=0;a<nw;a++){dcomplex z=Q[i+(size_t)a*n];d+=z.r*z.r+z.i*z.i;}
      if(!isfinite(d)||fabs(d-s->d[i])>1e-8)bad=1;
    }
    for(int first=0;first<n&&!bad;){
      int end=molecular_block_end(s,first),m=end-first;
      if(m>1){
        int lw=2*m-1;char job='V',uplo='U';
        dcomplex *G=malloc((size_t)m*m*sizeof(*G)),*work=malloc((size_t)lw*sizeof(*work));
        double *ev=malloc((size_t)m*sizeof(*ev)),*rw=malloc((size_t)(3*m-2)*sizeof(*rw));
        if(!G||!work||!ev||!rw)bad=1;
        if(!bad){
          for(int j=0;j<m;j++)for(int i=0;i<m;i++){
            dcomplex z={0,0};
            for(int a=0;a<nw;a++){
              dcomplex x=Q[first+i+(size_t)a*n],y=Q[first+j+(size_t)a*n];
              z.r+=x.r*y.r+x.i*y.i;z.i+=x.i*y.r-x.r*y.i;
            }
            G[i+(size_t)j*m]=z;
          }
          F77_NAME(zheev,ZHEEV)(&job,&uplo,&m,G,&m,ev,work,&lw,rw,&info);
          if(info)bad=1;
          double e=0;
          for(int j=first;j<end;j++)e+=s->E[j]/m;
          double t=exp(-fabs((e-mu)*beta)),f=e>=mu?t/(1+t):1/(1+t);
          for(int j=0;j<m&&!bad;j++){
            if(!isfinite(ev[j])||ev[j]<-1e-8||ev[j]>1+1e-8){bad=1;break;}
            sc[first+j]=e;sc[n+first+j]=f;sc[2*n+first+j]=-beta*t/((1+t)*(1+t));
            sc[3*n+first+j]=fmax(0,fmin(1,ev[j]));
            for(int i=0;i<n;i++){
              dcomplex z={0,0};
              for(int k=0;k<m;k++){
                dcomplex x=s->C[i+(size_t)(first+k)*n],y=G[k+(size_t)j*m];
                z.r+=x.r*y.r-x.i*y.i;z.i+=x.r*y.i+x.i*y.r;
              }
              C[i+(size_t)(first+j)*n]=z;
            }
          }
        }
        free(G);free(work);free(ev);free(rw);
      }
      first=end;
    }
    free(lu);free(Q);free(ip);
    if(!bad)printf("[cRPA] Isolated target projector: rotated %d roundoff-degenerate KS blocks\n",blocks);
  }
  if(MPI_Bcast(&bad,1,MPI_INT,root,comm)!=MPI_SUCCESS||bad){free(C);free(sc);return 1;}
  if(MPI_Bcast(C,2*n*n,MPI_DOUBLE,root,comm)!=MPI_SUCCESS||
     MPI_Bcast(sc,4*n,MPI_DOUBLE,root,comm)!=MPI_SUCCESS){free(C);free(sc);return 1;}
  s->C=C;s->E=sc;s->f=sc+n;s->df=sc+2*n;s->d=sc+3*n;
  *owned_c=C;*owned_scalars=sc;
  return 0;
}

/* Finite molecular response. Preserve integer closed-shell C1; use
   the thermal fixed-number static response for general C2 states. */
static int isolated_run(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
    const CRPA_AO *ao,CRPA_OpenMXContext *ctx,const CRPA_EwaldOptions *ewald,
    double cutoff,int nfreq,const dcomplex *frequency,dcomplex *bare,dcomplex *screened)
{
  int rank,nr,bad=0,all=0,np=0,closed=0;
  CRPA_State molecular={0};
  CRPA_Pair *pair=NULL;
  CRPA_ReciprocalTable *table=NULL;
  dcomplex *v=NULL,*L=NULL;
  double *occupation=NULL,*rotated_scalars=NULL,nelec=0;
  dcomplex *rotated_c=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  bad=!state||!ewald||!frequency||nfreq<=0||opt.nk!=1||opt.nw<=0||
      opt.root<0||opt.root>=nr||opt.chol_trace_tol!=0||
      opt.symmetry!=CRPA_SYMMETRY_NONE||!isfinite(cutoff)||cutoff<0;
  if(!bad)bad=(state->nspinor!=0&&state->nspinor!=2)||
      (state->collinear&&state->nspinor!=2)||
      state->nao<=0||state->nao>INT_MAX/2||
      state->nb!=(state->nspinor?2*state->nao:state->nao)||
      state->nb<=1||!state->f||!state->df||!state->E||!isfinite(opt.kbt)||opt.kbt<=0;
  if(!bad){
    molecular=*state;
    double count=0;
    for(int i=0;i<state->nb;i++){
      if(!isfinite(state->f[i])||state->f[i]<0||state->f[i]>1)bad=1;
      count+=(state->nspinor?1:2)*state->f[i];
    }
    for(int i=1;i<=atomnum;i++)nelec+=Spe_Core_Charge[WhatSpecies[i]];
    nelec-=system_charge;
    closed=CRPA_IsolatedClosedShell(state,nelec);
    if(!isfinite(nelec)||(!closed&&fabs(nelec-count)>1e-8))bad=1;
    if(closed){
      occupation=malloc((size_t)state->nb*sizeof(*occupation));
      if(!occupation)bad=1;
      else for(int i=0;i<state->nb;i++)occupation[i]=state->f[i]>=0.5?1.0:0.0;
    }
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){
    if(rank==opt.root)fprintf(stderr,"CRPA: isolated full-band state or common-mu electron count is inconsistent\n");
    bad=1;goto done;
  }
  if(closed){
    molecular.f=occupation;opt.kbt=0;
    if(rank==opt.root){
      int nocc=(int)(nelec/2+0.5);
      printf("[cRPA] Isolated integer closed shell: electrons=%.12g charge=%.12g gap_Ha=%.12g (SCF mu retained)\n",
             nelec,system_charge,state->E[nocc]-state->E[nocc-1]);fflush(stdout);
    }
  }else{
    if(opt.constrained&&molecular_rotate(comm,opt.root,&molecular,ChemP,1.0/opt.kbt,
                                         &rotated_c,&rotated_scalars)){
      if(rank==opt.root)fprintf(stderr,"CRPA: isolated degenerate projector reconstruction/rotation failed\n");
      bad=1;goto done;
    }
    if(rank==opt.root)printf("[cRPA] Isolated thermal fixed-N: electrons=%.12g charge=%.12g kBT_Ha=%.12g\n",nelec,system_charge,opt.kbt);
  }
  bad=CRPA_BuildIsolatedPairs(state->nao,ao,&np,&pair);
  if(!bad&&(long long)np*np>INT_MAX/2)bad=1;
  if(!bad&&rank==opt.root){v=malloc((size_t)np*np*sizeof(*v));bad=!v;}
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){bad=1;goto done;}
  if(CRPA_ReciprocalPrepare(comm,opt.root,np,pair,ao,CRPA_OpenMX_Orbital,ctx,
         crpa_ao_type,crpa_radial,ewald,1,0,&table)){bad=1;goto done;}
  bad=CRPA_IsolatedCoulomb(comm,opt.root,np,table,ewald,v);
  CRPA_ReciprocalFree(table);table=NULL;
  if(!bad&&rank==opt.root)bad=CRPA_Factor(np,v,cutoff,&opt.na,&L);
  free(v);v=NULL;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){bad=1;goto done;}
  if(MPI_Bcast(&opt.na,1,MPI_INT,opt.root,comm)!=MPI_SUCCESS||
     opt.na<=0||(long long)opt.na*np>INT_MAX/2){bad=1;goto done;}
  if(rank!=opt.root)L=malloc((size_t)opt.na*np*sizeof(*L));
  bad=!L;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all){bad=1;goto done;}
  if(MPI_Bcast(L,2*opt.na*np,MPI_DOUBLE,opt.root,comm)!=MPI_SUCCESS){bad=1;goto done;}
  opt.np=np;opt.response=NULL;
  size_t nout=CRPA_OutputCount(&opt);
  if(!nout||nout>SIZE_MAX/(size_t)nfreq/sizeof(dcomplex)){bad=1;goto done;}
  if(rank==opt.root){printf("[cRPA] Isolated Coulomb rank %d/%d; molecular response\n",opt.na,np);fflush(stdout);}
  for(int iw=0;iw<nfreq;){
    int count=nfreq-iw,tile=opt.frequency_tile>0?opt.frequency_tile:1;
    if(count>tile)count=tile;
    if(CRPA_ResponseIsolatedBatch(comm,&opt,&molecular,pair,L,count,frequency+iw,
       rank==opt.root?bare+(size_t)iw*nout:NULL,
       rank==opt.root?screened+(size_t)iw*nout:NULL)){bad=1;break;}
    iw+=count;
  }
done:
  CRPA_ReciprocalFree(table);free(v);free(L);free(pair);free(occupation);free(rotated_c);free(rotated_scalars);
  return bad;
}

static int openmx_run(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
                const int *kq,const int *MP,const double q[3],
                const CRPA_EwaldOptions *ewald,double cutoff,
                int nfreq,const dcomplex *frequency,
                dcomplex *bare,dcomplex *screened,int nq,const double (*qlist)[3],
                const double *qweight,int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
                const CRPA_GammaPlan *plan,const CRPA_State *aux,int aux_nk,int isolated)
{
  int GA_AN,wan,tno,i,j,nao=0,bad=0,global;
  CRPA_AO *ao=NULL;
  CRPA_OpenMXContext c={0};
  CRPA_ReciprocalTable *table=NULL;
  CRPA_EwaldOptions eo={0};
  CRPA_Pair *products=NULL;int np=0;
  double a[3][3],b[3][3];
  /* Contracted orbitals require globally available CntCoes; do not
     silently substitute the primitive PAOs. */
  if(!MP||!state||Cnt_switch!=0||atomnum<=0||
     !((SpinP_switch==0&&SO_switch==0&&state[0].nspinor==0)||
       ((SpinP_switch==1||SpinP_switch==3)&&state[0].nspinor==2&&(!isolated||opt.symmetry==CRPA_SYMMETRY_NONE))))
    bad=1;
  if(!bad)for(GA_AN=1;GA_AN<=atomnum;GA_AN++){
    wan=WhatSpecies[GA_AN];tno=Spe_Total_CNO[wan];
    if(tno<=0||tno!=Spe_Total_NO[wan]||nao>INT_MAX-tno){bad=1;break;}
    nao+=tno;if(tno>c.max_no)c.max_no=tno;
  }
  if(!bad){
    c.nao=nao;c.nthreads=omp_get_max_threads();
    if(c.nthreads<=0||(size_t)c.nthreads>SIZE_MAX/(size_t)c.max_no/sizeof(double))bad=1;
    if(!bad){
      c.chi=malloc((size_t)c.nthreads*c.max_no*sizeof(*c.chi));
      c.cache=calloc((size_t)c.nthreads,sizeof(*c.cache));
      if(!c.chi||!c.cache)bad=1;
    }
    ao=calloc((size_t)nao,sizeof(*ao));
    c.GA_AN=calloc((size_t)nao,sizeof(*c.GA_AN));
    c.orb=malloc((size_t)nao*sizeof(*c.orb));
    if(!ao||!c.GA_AN||!c.orb||state[0].nao!=nao)bad=1;
  }
  if(!bad)for(GA_AN=1;GA_AN<=atomnum;GA_AN++){
    wan=WhatSpecies[GA_AN];tno=Spe_Total_CNO[wan];
    /* MP is the one-based AO offset used by the OpenMX CWF routine. */
    if(MP[GA_AN]<1||MP[GA_AN]>nao-tno+1){bad=1;break;}
    for(i=0;i<tno;i++){
      int k=MP[GA_AN]-1+i;
      if(c.GA_AN[k]){bad=1;break;}
      c.GA_AN[k]=GA_AN;c.orb[k]=i;
      ao[k].rc=Spe_Atom_Cut1[wan];
      ao[k].atom=GA_AN;ao[k].guides=CWF_Guiding_Orbital==3?0:CWF_Num_predefined[wan];
      if(crpa_ao_type(&c,k,&ao[k].species,&ao[k].orb,&ao[k].ell,&ao[k].radial,&ao[k].mag))bad=1;
      for(j=0;j<3;j++)ao[k].tau[j]=Gxyz[GA_AN][j+1];
    }
  }
  if(!bad)for(i=0;i<nao;i++)if(!c.GA_AN[i])bad=1;
  if(!isolated)for(i=0;i<3;i++)for(j=0;j<3;j++){
    a[i][j]=tv[i+1][j+1];b[i][j]=rtv[i+1][j+1];
  }
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
  if(!global&&isolated){
    global=isolated_run(comm,opt,state,ao,&c,ewald,cutoff,nfreq,frequency,bare,screened);
    goto done;
  }
  if(!global&&ewald&&ewald->reciprocal){
    eo=*ewald;
    int exchange=plan&&!state[0].nspinor&&opt.symmetry!=CRPA_SYMMETRY_NONE&&!eo.reciprocal_cholesky;
    if(!frequency||nfreq<=0)exchange=0;
    else for(int iw=0;iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0)exchange=0;
    bad=CRPA_BuildPairs(nao,ao,a,b,&np,&products);
    if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
    if(!global)global=CRPA_ReciprocalPrepare(comm,opt.root,np,products,ao,CRPA_OpenMX_Orbital,&c,
                          crpa_ao_type,crpa_radial,&eo,exchange,exchange&&opt.symmetry==CRPA_SYMMETRY_COVARIANT,&table);
    if(!global&&!state[0].nspinor&&opt.symmetry==CRPA_SYMMETRY_COVARIANT&&!CRPA_ReciprocalCovariant(table)){
      int rank;MPI_Comm_rank(comm,&rank);
      if(rank==opt.root)fprintf(stderr,"CRPA: covariant shell quadrature is not supported for these AO/grid settings\n");
      global=1;
    }
    if(!global&&eo.overlap_check)
      global=CRPA_ReciprocalOverlapCheck(comm,opt.root,table,products,opt.nk,state);
    free(products);products=NULL;
    eo.table=table;ewald=&eo;
  }
  if(!global){
    if(plan)global=CRPA_BZGammaA(comm,opt,plan,state,aux,aux_nk,ao,nao,a,b,
       nR,R,ngroups,cache_bytes,CRPA_OpenMX_Orbital,&c,ewald,cutoff,nfreq,
       frequency,bare,screened);
    else if(nq>0)global=CRPA_MeshFiniteQ(comm,opt,state,ao,nao,a,b,nq,qlist,kq,qweight,
       nR,R,ngroups,cache_bytes,CRPA_OpenMX_Orbital,&c,ewald,cutoff,
       nfreq,frequency,bare,screened);
    else global=CRPA_Main(comm,opt,state,kq,ao,nao,a,b,q,
       CRPA_OpenMX_Orbital,&c,ewald,cutoff,nfreq,frequency,bare,screened);
  }
done:
  CRPA_ReciprocalFree(table);
  free(ao);free(c.GA_AN);free(c.orb);free(c.chi);free(c.cache);
  return global;
}
int CRPA_OpenMX(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
                const int *kq,const int *MP,const double q[3],
                const CRPA_EwaldOptions *ewald,double cutoff,
                int nfreq,const dcomplex *frequency,
                dcomplex *bare,dcomplex *screened)
{
  return openmx_run(comm,opt,state,kq,MP,q,ewald,cutoff,nfreq,frequency,
                    bare,screened,0,NULL,NULL,0,NULL,0,0,NULL,NULL,0,0);
}

int CRPA_OpenMXCapturedIsolated(MPI_Comm comm,CRPA_Options opt,const CRPA_Capture *cap,
                 const int *MP,const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,dcomplex *bare,dcomplex *screened)
{
  int bad=!cap||!cap->finished||!cap->state||cap->nk!=1||cap->panels.target||
      opt.nk!=1||opt.nw!=cap->nw||!MP||Solver!=2,all;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||all)return 1;
  return openmx_run(comm,opt,cap->state,NULL,MP,NULL,ewald,cutoff,nfreq,frequency,
        bare,screened,0,NULL,NULL,0,NULL,1,0,NULL,NULL,0,1);
}

/* Entry after CRPA_CaptureFinish on the parent communicator. */
int CRPA_OpenMXCapturedQ(MPI_Comm comm,CRPA_Options opt,const CRPA_Capture *cap,
                 const int dims[3],const int qstep[3],const int *MP,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened)
{
  int bad=0,global,nk=1,*map=NULL;
  double q[3];
  if(!cap||!cap->state||!cap->finished||cap->panels.target||!dims||!qstep||!MP)bad=1;
  if(!bad)for(int l=0;l<3;l++){
    if(dims[l]<=0||nk>INT_MAX/dims[l]){bad=1;break;}
    nk*=dims[l];q[l]=(double)qstep[l]/dims[l];
  }
  if(!bad&&(nk!=cap->nk||opt.nk!=nk||opt.nw!=cap->nw))bad=1;
  if(!bad){
    map=malloc((size_t)nk*sizeof(*map));
    if(!map||CRPA_CaptureKQ(dims,qstep,map))bad=1;
  }
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
  if(!global){
    opt.kbt=cap->kbt;
    global=CRPA_OpenMX(comm,opt,cap->state,map,MP,q,ewald,cutoff,
             nfreq,frequency,bare,screened);
  }
  free(map);return global;
}

int CRPA_OpenMXCapturedMesh(MPI_Comm comm,CRPA_Options opt,const CRPA_Capture *cap,
                 const int dims[3],int nq,const int (*qstep)[3],const double *qweight,
                 int nR,const int (*R)[3],int ngroups,size_t cache_bytes,const int *MP,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened)
{
  int bad=0,global,nk=1,*map=NULL;
  double (*q)[3]=NULL;
  if(!cap||!cap->finished||!cap->state||cap->panels.target||!dims||!qstep||!qweight||!MP||nq<=0)bad=1;
  if(!bad)for(int l=0;l<3;l++){
    if(dims[l]<=0||nk>INT_MAX/dims[l]){bad=1;break;}
    nk*=dims[l];
  }
  if(!bad&&(nk!=cap->nk||opt.nk!=nk||opt.nw!=cap->nw||
      (size_t)nq>SIZE_MAX/(size_t)nk/sizeof(*map)||
      (size_t)nq>SIZE_MAX/sizeof(*q)))bad=1;
  if(!bad){
    map=malloc((size_t)nq*nk*sizeof(*map));q=malloc((size_t)nq*sizeof(*q));
    if(!map||!q)bad=1;
  }
  if(!bad)for(int iq=0;iq<nq;iq++){
    for(int l=0;l<3;l++)q[iq][l]=(double)qstep[iq][l]/dims[l];
    bad|=CRPA_CaptureKQ(dims,qstep[iq],map+(size_t)iq*nk);
  }
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
  if(!global){
    opt.kbt=cap->kbt;
    global=openmx_run(comm,opt,cap->state,map,MP,NULL,ewald,cutoff,nfreq,
             frequency,bare,screened,nq,(const double (*)[3])q,qweight,nR,R,ngroups,cache_bytes,NULL,NULL,0,0);
  }
  free(map);free(q);return global;
}

/* Both captures are produced from the same converged Hamiltonian,
   chemical potential, temperature and CWF construction. The caller must
   actually generate the refined mesh; the bridge does not interpolate. */
int CRPA_OpenMXCapturedBZ(MPI_Comm comm,CRPA_Options opt,
                 const CRPA_GammaPlan *plan,const CRPA_Capture *main,
                 const CRPA_Capture *aux,const int *MP,
                 int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
                 const CRPA_EwaldOptions *ewald,double cutoff,
                 int nfreq,const dcomplex *frequency,
                 dcomplex *bare,dcomplex *screened)
{
  int bad=!plan||!main||!aux||!MP,global;
  if(!bad)bad=!main->finished||!aux->finished||!main->state||!aux->state||
       main->nk!=plan->nk||aux->nk!=plan->naux||main->nao!=aux->nao||
       main->nb!=aux->nb||main->nw!=aux->nw||opt.nw!=main->nw||
       main->state[0].nspinor!=aux->state[0].nspinor||
       main->kbt!=aux->kbt||main->mu!=aux->mu||opt.nk!=main->nk||main->panels.target||
       (aux->panels.target&&(!aux->generated||opt.symmetry!=CRPA_SYMMETRY_COVARIANT||
        !ewald||!ewald->reciprocal||ewald->reciprocal_cholesky||opt.solver_block<=0));
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  if(global)return 1;
  opt.kbt=main->kbt;
  opt.generated[0]=main->generated;opt.generated[1]=aux->generated;
  opt.coeff_panels=aux->panels.target?&aux->panels:NULL;
  return openmx_run(comm,opt,main->state,NULL,MP,NULL,ewald,cutoff,
        nfreq,frequency,bare,screened,0,NULL,NULL,nR,R,ngroups,cache_bytes,
        plan,aux->state,aux->nk,0);
}
#endif
