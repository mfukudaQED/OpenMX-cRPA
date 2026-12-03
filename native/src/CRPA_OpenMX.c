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
      in->ewald.ft_nphi,mu,beta,crpa_poly_weight,&window,&run->primary))
    CRPA_DriverAbort("primary covariant H/S, guide or symmetry multiplet unsupported");
  run->completed=1;
  double charge=0;
  for(int k=0;k<run->primary.nk;k++)for(int i=0;i<n;i++)
    charge+=2*run->primary.state[k].weight*run->primary.state[k].f[i];
  if(rank==Host_ID){printf("[cRPA] Covariant primary charge %.12g; original %.12g; delta %.6g at fixed mu\n",
       charge,charge0,charge-charge0);fflush(stdout);}
  if(CRPA_CovariantMesh(comm,Host_ID,n,nw,run->plan.auxdims,run->origin[1],ao,a,b,nHS,hs,guide,
      in->ewald.ft_nphi,mu,beta,crpa_poly_weight,&window,&run->auxiliary))
    CRPA_DriverAbort("auxiliary covariant H/S, guide or symmetry multiplet unsupported");
  run->completed=2;
  free(ao);free(guide);free(hs);free(c.GA_AN);free(c.orb);
}

static int openmx_run(MPI_Comm comm,CRPA_Options opt,const CRPA_State *state,
                const int *kq,const int *MP,const double q[3],
                const CRPA_EwaldOptions *ewald,double cutoff,
                int nfreq,const dcomplex *frequency,
                dcomplex *bare,dcomplex *screened,int nq,const double (*qlist)[3],
                const double *qweight,int nR,const int (*R)[3],int ngroups,size_t cache_bytes,
                const CRPA_GammaPlan *plan,const CRPA_State *aux,int aux_nk)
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
  if(!MP||!state||SpinP_switch!=0||SO_switch!=0||Cnt_switch!=0||atomnum<=0)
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
      ao[k].atom=GA_AN;ao[k].guides=CWF_Num_predefined[wan];
      if(crpa_ao_type(&c,k,&ao[k].species,&ao[k].orb,&ao[k].ell,&ao[k].radial,&ao[k].mag))bad=1;
      for(j=0;j<3;j++)ao[k].tau[j]=Gxyz[GA_AN][j+1];
    }
  }
  if(!bad)for(i=0;i<nao;i++)if(!c.GA_AN[i])bad=1;
  for(i=0;i<3;i++)for(j=0;j<3;j++){
    a[i][j]=tv[i+1][j+1];b[i][j]=rtv[i+1][j+1];
  }
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
  if(!global&&ewald&&ewald->reciprocal){
    eo=*ewald;
    int exchange=plan&&opt.symmetry!=CRPA_SYMMETRY_NONE&&!eo.reciprocal_cholesky;
    if(!frequency||nfreq<=0)exchange=0;
    else for(int iw=0;iw<nfreq;iw++)if(frequency[iw].r!=0||frequency[iw].i!=0)exchange=0;
    bad=CRPA_BuildPairs(nao,ao,a,b,&np,&products);
    if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)global=1;
    if(!global)global=CRPA_ReciprocalPrepare(comm,opt.root,np,products,ao,CRPA_OpenMX_Orbital,&c,
                          crpa_ao_type,crpa_radial,&eo,exchange,exchange&&opt.symmetry==CRPA_SYMMETRY_COVARIANT,&table);
    if(!global&&opt.symmetry==CRPA_SYMMETRY_COVARIANT&&!CRPA_ReciprocalCovariant(table)){
      int rank;MPI_Comm_rank(comm,&rank);
      if(rank==opt.root)fprintf(stderr,"CRPA: covariant shell quadrature is not supported for these AO/grid settings\n");
      global=1;
    }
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
                    bare,screened,0,NULL,NULL,0,NULL,0,0,NULL,NULL,0);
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
  if(!cap||!cap->state||!cap->finished||!dims||!qstep||!MP)bad=1;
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
  if(!cap||!cap->finished||!cap->state||!dims||!qstep||!qweight||!MP||nq<=0)bad=1;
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
             frequency,bare,screened,nq,(const double (*)[3])q,qweight,nR,R,ngroups,cache_bytes,NULL,NULL,0);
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
       main->kbt!=aux->kbt||main->mu!=aux->mu||opt.nk!=main->nk;
  if(MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  if(global)return 1;
  opt.kbt=main->kbt;
  opt.generated[0]=main->generated;opt.generated[1]=aux->generated;
  return openmx_run(comm,opt,main->state,NULL,MP,NULL,ewald,cutoff,
        nfreq,frequency,bare,screened,0,NULL,NULL,nR,R,ngroups,cache_bytes,
        plan,aux->state,aux->nk);
}
#endif
