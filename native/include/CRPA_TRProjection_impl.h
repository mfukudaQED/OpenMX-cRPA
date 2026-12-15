/* Included by CRPA_Main.c in the OpenMX build only.
   Explicit numerical TR projection of already captured full meshes.
   Never reconstruct an irreducible mesh or change the upstream CWFs. */
#ifndef CRPA_TR_PROJECTION_IMPL_H
#define CRPA_TR_PROJECTION_IMPL_H

#define CRPA_TR_ODD_LIMIT_HA 1.0e-9

void CRPA_SetProjectedTRState(const CRPA_State *state)
{
  spin_projected_primary=state;
}

typedef struct {
  dcomplex *ab,*ba,*lu,*H,*odd,*tmp,*Vmate,*Qtmp,*U,*Uref;
  double *ev,*odd_ev;
  int *ip,*mate;
  double stats[4];
} CRPA_TRWork;

static void tr_work_free(CRPA_TRWork *w)
{
  free(w->ab);free(w->ba);free(w->lu);free(w->H);free(w->odd);
  free(w->tmp);free(w->Vmate);free(w->Qtmp);free(w->U);free(w->Uref);
  free(w->ev);free(w->odd_ev);free(w->ip);free(w->mate);
}

static int tr_work_alloc(CRPA_TRWork *w,int n,int nw,int nk)
{
  if(n<=0||nw<=0||nw>n||nk<=0||2LL*nw*nw>INT_MAX||n>INT_MAX-2*nw||
     (size_t)n>SIZE_MAX/sizeof(dcomplex)/(size_t)(n+2*nw))return 1;
  size_t nn=(size_t)n*n,nq=(size_t)n*nw,nu=(size_t)nw*nw;
  size_t nrhs=nn+2*nq;
  w->ab=malloc(nrhs*sizeof(dcomplex));w->ba=malloc(nrhs*sizeof(dcomplex));
  w->lu=malloc(nn*sizeof(dcomplex));w->H=malloc(nn*sizeof(dcomplex));
  w->odd=malloc(nn*sizeof(dcomplex));w->tmp=malloc(nn*sizeof(dcomplex));
  w->Vmate=malloc(nn*sizeof(dcomplex));w->Qtmp=malloc(nq*sizeof(dcomplex));
  w->U=malloc(nu*sizeof(dcomplex));w->Uref=malloc(nu*sizeof(dcomplex));
  w->ev=malloc((size_t)n*sizeof(double));w->odd_ev=malloc((size_t)n*sizeof(double));
  w->ip=malloc((size_t)n*sizeof(int));w->mate=malloc((size_t)nk*sizeof(int));
  return !w->ab||!w->ba||!w->lu||!w->H||!w->odd||!w->tmp||!w->Vmate||
         !w->Qtmp||!w->U||!w->Uref||!w->ev||!w->odd_ev||!w->ip||!w->mate;
}

/* Theta=i sigma_y K in the original spin-major PAO convention. */
static void tr_columns(const dcomplex *C,int n,int cols,dcomplex *out)
{
  int nao=n/2;
  for(int j=0;j<cols;j++)for(int i=0;i<nao;i++){
    dcomplex x=C[i+(size_t)j*n],y=C[i+nao+(size_t)j*n];
    out[i+(size_t)j*n]=sconj(y);
    out[i+nao+(size_t)j*n]=(dcomplex){-x.r,x.i};
  }
}

/* Only the spectral condition is deferred until after projecting H.
   Keep the strict metric and unitarity; use the approved CWF residual norm.
   rhs returns B=C_target^{-1} Theta C_source, Q_target and transformed Q. */
static int tr_dual(const CRPA_State *target,const CRPA_State *source,
                   double kbt,dcomplex *rhs,CRPA_TRWork *w,const dcomplex *ref,int check_spectrum)
{
  int n=target->nb,nw=target->nw;
  tr_columns(source->C,n,n,rhs);
  tr_columns(source->A,n,nw,rhs+(size_t)n*(n+nw));
  return spinor_sewing_checked(source,target,1,1,kbt,w->lu,rhs,w->U,w->ip,1,check_spectrum,ref,w->stats);
}

/* Check the physical antiunitary square in the two original KS frames. */
static int tr_square(int n,CRPA_TRWork *w)
{
  const dcomplex one={1,0},zero={0,0};
  for(size_t i=0;i<(size_t)n*n;i++)w->tmp[i]=sconj(w->ba[i]);
  cblas_zgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,n,n,
     &one,w->ab,n,w->tmp,n,&zero,w->lu,n);
  for(int j=0;j<n;j++)for(int i=0;i<n;i++)
    if(!sclose(w->lu[i+(size_t)j*n],(dcomplex){-(i==j),0},1,2*n))return 1;
  return 0;
}

static int tr_rotate(CRPA_Capture *c,int k,const dcomplex *V,
                     const dcomplex *Q,const double *ev,CRPA_TRWork *w)
{
  int n=c->nb,nw=c->nw;
  const dcomplex one={1,0},zero={0,0};
  dcomplex *C=c->C+(size_t)k*n*n;
  cblas_zgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,n,n,
     &one,C,n,V,n,&zero,w->tmp,n);
  cblas_zgemm(CblasColMajor,CblasConjTrans,CblasNoTrans,n,nw,n,
     &one,V,n,Q,n,&zero,w->Qtmp,n);
  double *d=c->d+(size_t)k*n;
  for(int i=0;i<n;i++){
    double x=0;
    for(int j=0;j<nw;j++){
      dcomplex z=w->Qtmp[i+(size_t)j*n];
      x+=z.r*z.r+z.i*z.i;
    }
    if(!isfinite(x)||x<0||x>1+1e-8||!isfinite(ev[i]))return 1;
    d[i]=fmin(x,1);
  }
  memcpy(C,w->tmp,(size_t)n*n*sizeof(*C));
  memcpy(c->E+(size_t)k*n,ev,(size_t)n*sizeof(*ev));
  return 0;
}

static int tr_hamiltonian(const CRPA_State *target,const CRPA_State *source,
    int k,int m,const dcomplex *B,CRPA_TRWork *w,double *max_odd)
{
  int n=target->nb;
  const dcomplex one={1,0},zero={0,0};
  /* E(k) and B E(-k) B^H are both in the target's orthonormal KS frame.
     Use Hermitian eigenspectrum for the actual operator norm, not just
     sorted eigenvalue differences or a moment cancellation test. */
  for(int j=0;j<n;j++)for(int i=0;i<n;i++){
    dcomplex x=B[i+(size_t)j*n];
    w->tmp[i+(size_t)j*n]=(dcomplex){x.r*source->E[j],x.i*source->E[j]};
  }
  cblas_zgemm(CblasColMajor,CblasNoTrans,CblasConjTrans,n,n,n,
     &one,w->tmp,n,B,n,&zero,w->H,n);
  for(int j=0;j<n;j++)for(int i=0;i<=j;i++){
    dcomplex z=w->H[i+(size_t)j*n],t=sconj(w->H[j+(size_t)i*n]);
    double re=.5*(z.r+t.r),im=i==j?0:.5*(z.i+t.i),e=i==j?target->E[i]:0;
    dcomplex h={.5*(e+re),.5*im},o={.5*(e-re),-.5*im};
    w->H[i+(size_t)j*n]=h;w->H[j+(size_t)i*n]=sconj(h);
    w->odd[i+(size_t)j*n]=o;w->odd[j+(size_t)i*n]=sconj(o);
  }
  int info=LAPACKE_zheevd(LAPACK_COL_MAJOR,'N','L',n,
                   (lapack_complex_double*)w->odd,n,w->odd_ev);
  if(info)return 1;
  double norm=fmax(fabs(w->odd_ev[0]),fabs(w->odd_ev[n-1]));
  if(!isfinite(w->odd_ev[0])||!isfinite(w->odd_ev[n-1])||norm>CRPA_TR_ODD_LIMIT_HA){
    fprintf(stderr,"[cRPA] Numerical TR rejected: k=%d mate=%d ||Hodd||2=%.12e Ha limit=%.12e\n",
            k,m,norm,CRPA_TR_ODD_LIMIT_HA);
    return 1;
  }
  *max_odd=fmax(*max_odd,norm);
  return 0;
}

static int tr_pair(CRPA_Capture *c,int k,int m,CRPA_TRWork *w,double *max_odd,int project)
{
  const CRPA_State *a=c->state+k,*b=c->state+m;
  int n=c->nb,nw=c->nw;
  const dcomplex one={1,0},zero={0,0};
  if(tr_dual(a,b,c->kbt,w->ab,w,w->Uref,!project)||
     tr_dual(b,a,c->kbt,w->ba,w,w->Uref,!project)||
     tr_square(n,w)){
    fprintf(stderr,"[cRPA] Numerical TR rejected: metric, Theta^2 or constant CWF sewing at k=%d mate=%d\n",k,m);
    return 1;
  }
  if(!project)return 0; /* Recheck the final gauge and common occupations. */
  /* Evaluate the operator bound independently at both members of a pair,
     then keep the projected Hamiltonian in k's original KS frame. */
  if(k!=m&&tr_hamiltonian(b,a,m,k,w->ba,w,max_odd))return 1;
  if(tr_hamiltonian(a,b,k,m,w->ab,w,max_odd))return 1;
  int info=LAPACKE_zheevd(LAPACK_COL_MAJOR,'V','L',n,
                    (lapack_complex_double*)w->H,n,w->ev);
  if(info)return 1;
  if(k==m){
    /* The projected Hamiltonian at a TRIM has even-dimensional eigenspaces.
       Average only residual eigensolver roundoff in each actual Kramers pair,
       never use the physical 1e-9 Ha bound as a degeneracy window. */
    for(int i=0;i<n;i+=2){
      double e=w->ev[i],f=w->ev[i+1];
      if(!isfinite(e)||!isfinite(f)||
         fabs(e-f)>64*DBL_EPSILON*fmax(1,fmax(fabs(e),fabs(f)))){
        fprintf(stderr,"[cRPA] Numerical TR rejected: projected TRIM k=%d pair=%d splitting=%.12e Ha\n",k,i/2,fabs(e-f));
        return 1;
      }
      w->ev[i]=w->ev[i+1]=.5*e+.5*f;
    }
  }else{
    /* Rotate the independently captured partner's original complete basis
       by B(-k) conj(V(k)); share the projected energies exactly. This is
       a paired basis rotation after full capture, not irreducible k solving. */
    for(size_t i=0;i<(size_t)n*n;i++)w->tmp[i]=sconj(w->H[i]);
    cblas_zgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,n,n,
       &one,w->ba,n,w->tmp,n,&zero,w->Vmate,n);
  }
  if(tr_rotate(c,k,w->H,w->ab+(size_t)n*n,w->ev,w))return 1;
  if(k!=m&&tr_rotate(c,m,w->Vmate,w->ba+(size_t)n*n,w->ev,w))return 1;
  return 0;
}

/* Every node has a full captured replica. Within it, one rank owns each
   disjoint {k,-k} pair, and the shared window is synchronized once. */
static int tr_sync(CRPA_Capture *c)
{
  if(!c->shared)return 0;
  int bad=MPI_Win_sync(c->coeff_win)!=MPI_SUCCESS;
  bad|=MPI_Barrier(c->node)!=MPI_SUCCESS;
  bad|=MPI_Win_sync(c->coeff_win)!=MPI_SUCCESS;
  return bad;
}

static int tr_project_mesh(MPI_Comm comm,int root,CRPA_Capture *c,
    const int dims[3],const double origin[3],const char *label,
    dcomplex *ref,int have_ref,int project)
{
  int rank,r=0,nr=1,bad=0,n=c->nb,nw=c->nw,pairs=0,trim=0;
  MPI_Comm_rank(comm,&rank);
  CRPA_TRWork w={0};
  bad=!c->finished||c->collinear||!c->state||c->nk<=0||
      c->state[0].nspinor!=2||n!=c->nao||n!=2*c->state[0].nao||
      (n%2)||!c->C||!c->A||!c->E||!c->f||!c->df||!c->d||
      c->panels.target||!dims||!origin||!(c->kbt>0);
  if(!bad)bad=tr_work_alloc(&w,n,nw,c->nk);
  if(agreed(comm,bad)){tr_work_free(&w);return 1;}
  if(c->shared){r=c->node_rank;MPI_Comm_size(c->node,&nr);}
  CRPA_SpatialOp op={0};
  for(int i=0;i<3;i++)op.Q[i][i]=-1;
  for(int k=0;k<c->nk;k++){
    int m=spatial_kindex(&op,dims,origin,c->state[k].k);
    if(m<0||m>=c->nk){bad=1;break;}
    w.mate[k]=m;
  }
  for(int k=0;k<c->nk&&!bad;k++){
    int m=w.mate[k];
    if(w.mate[m]!=k||c->state[m].weight!=c->state[k].weight||
       c->state[k].nb!=n||c->state[k].nw!=nw||c->state[k].nspinor!=2){bad=1;break;}
    if(k<=m)pairs++;
    if(k==m)trim++;
  }
  if(agreed(comm,bad)){tr_work_free(&w);return 1;}
  if(rank==root){
    bad=tr_dual(c->state,c->state+w.mate[0],c->kbt,w.ab,&w,have_ref?ref:NULL,!project);
    if(!bad){
      if(!have_ref)memcpy(ref,w.U,(size_t)nw*nw*sizeof(*ref));
      memcpy(w.Uref,ref,(size_t)nw*nw*sizeof(*w.U));
      const dcomplex one={1,0},zero={0,0};
      for(size_t i=0;i<(size_t)nw*nw;i++)w.tmp[i]=sconj(w.Uref[i]);
      cblas_zgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,nw,nw,nw,
         &one,w.Uref,nw,w.tmp,nw,&zero,w.lu,nw);
      for(int j=0;j<nw;j++)for(int i=0;i<nw;i++)
        if(!sclose(w.lu[i+(size_t)j*nw],(dcomplex){-(i==j),0},1,2*nw))bad=1;
      if(bad)fprintf(stderr,"[cRPA] Numerical TR rejected: CWF Theta^2\n");
    }
  }
  if(MPI_Bcast(&bad,1,MPI_INT,root,comm)!=MPI_SUCCESS||bad||
     MPI_Bcast(w.Uref,2*nw*nw,MPI_DOUBLE,root,comm)!=MPI_SUCCESS){
    tr_work_free(&w);return 1;
  }
  memcpy(ref,w.Uref,(size_t)nw*nw*sizeof(*ref));
  double max_odd=0,global_odd=0,global_stats[4]={0};
  for(int k=r;k<c->nk&&!bad;k+=nr)
    if(k<=w.mate[k])bad=tr_pair(c,k,w.mate[k],&w,&max_odd,project);
  if(project)bad|=tr_sync(c);
  if(agreed(comm,bad)){tr_work_free(&w);return 1;}
  if(MPI_Reduce(&max_odd,&global_odd,1,MPI_DOUBLE,MPI_MAX,root,comm)!=MPI_SUCCESS){
    tr_work_free(&w);return 1;
  }
  if(MPI_Reduce(w.stats,global_stats,4,MPI_DOUBLE,MPI_MAX,root,comm)!=MPI_SUCCESS){
    tr_work_free(&w);return 1;
  }
  tr_work_free(&w);
  if(rank==root)printf("[cRPA] Numerical TR %s %s CWF: subspace=%.12e constant=%.12e fixed=%.12e target=%.12e limit=%.12e\n",
                       label,project?"before":"after",global_stats[0],global_stats[1],global_stats[2],global_stats[3],CRPA_TR_CWF_LIMIT);
  if(!project)return 0;
  /* Reuse the roundoff-only weighted target canonicalization, with the
     projected E and freshly transformed d. The captured A is unchanged. */
  if(CRPA_CaptureSpinorGauge(comm,c))return 1;
  if(rank==root)printf("[cRPA] Numerical TR projection %s: %d full k, %d pairs, %d TRIM, max ||Hodd||2=%.12e Ha (limit %.12e)\n",
                       label,c->nk,pairs,trim,global_odd,CRPA_TR_ODD_LIMIT_HA);
  return 0;
}

static double tr_fermi(double e,double mu,double kbt)
{
  double x=(e-mu)*(1.0/kbt),t=exp(-fabs(x));
  return x>=0?t/(1+t):1/(1+t);
}

static double tr_electrons(const CRPA_Capture *c,double mu,int captured)
{
  double n=0;
  for(int k=0;k<c->nk;k++){
    const CRPA_State *s=c->state+k;
    double sum=0;
    for(int i=0;i<c->nb;i++)sum+=captured?s->f[i]:tr_fermi(s->E[i],mu,c->kbt);
    n+=s->weight*sum;
  }
  return n;
}

static int tr_mu(const CRPA_Capture *c,double electrons,double *mu)
{
  if(!isfinite(electrons)||!(electrons>0)||!(electrons<c->nb))return 1;
  double lo=c->E[0],hi=lo;
  for(int k=0;k<c->nk;k++)for(int i=0;i<c->nb;i++){
    double e=c->state[k].E[i];if(!isfinite(e))return 1;
    lo=fmin(lo,e);hi=fmax(hi,e);
  }
  double pad=fmax(1,64*c->kbt),tol=64*DBL_EPSILON*fmax(1,electrons);
  lo-=pad;hi+=pad;
  if(!isfinite(lo)||!isfinite(hi)||tr_electrons(c,lo,0)>electrons||
     tr_electrons(c,hi,0)<electrons)return 1;
  *mu=c->mu;
  if(fabs(tr_electrons(c,*mu,0)-electrons)<=tol)return 0;
  for(int it=0;it<160;it++){
    *mu=.5*lo+.5*hi;
    double n=tr_electrons(c,*mu,0);
    if(fabs(n-electrons)<=tol)return 0;
    if(n<electrons)lo=*mu;else hi=*mu;
  }
  return 1;
}
static int tr_occupations(CRPA_Capture *c,double mu)
{
  int r=0,nr=1;
  if(c->shared){r=c->node_rank;MPI_Comm_size(c->node,&nr);}
  double beta=1.0/c->kbt;
  for(int k=r;k<c->nk;k+=nr)for(int i=0;i<c->nb;i++){
    size_t j=(size_t)k*c->nb+i;
    double x=(c->E[j]-mu)*beta,t=exp(-fabs(x));
    c->f[j]=x>=0?t/(1+t):1/(1+t);
    c->df[j]=-beta*t/((1+t)*(1+t));
  }
  c->mu=mu;
  return tr_sync(c);
}

int CRPA_ProjectPeriodicTR(MPI_Comm comm,int root,CRPA_Capture *main,CRPA_Capture *aux,
    const int dims[3],const int adims[3],const double origin[3],const double aorigin[3],
    double electrons)
{
  int rank,bad=0;
  MPI_Comm_rank(comm,&rank);
  bad=!main||!aux||!main->finished||!aux->finished||main->mu!=aux->mu||
      main->kbt!=aux->kbt||main->nb!=aux->nb||main->nw!=aux->nw||
      !(electrons>0)||electrons>=main->nb;
  if(agreed(comm,bad))return 1;
  double old_mu=main->mu,mu=old_mu,old_main=0,old_aux=0;
  if(rank==root){old_main=tr_electrons(main,old_mu,1);old_aux=tr_electrons(aux,old_mu,1);}
  int nw=main->nw;
  bad=nw<=0||2LL*nw*nw>INT_MAX;
  dcomplex *ref=bad?NULL:malloc((size_t)nw*nw*sizeof(*ref));
  bad|=!ref;
  if(agreed(comm,bad)){free(ref);return 1;}
  if(tr_project_mesh(comm,root,main,dims,origin,"primary",ref,0,1)||
     tr_project_mesh(comm,root,aux,adims,aorigin,"auxiliary",ref,1,1)){free(ref);return 1;}
  if(rank==root)bad=tr_mu(main,electrons,&mu);
  if(MPI_Bcast(&bad,1,MPI_INT,root,comm)!=MPI_SUCCESS||bad||
     MPI_Bcast(&mu,1,MPI_DOUBLE,root,comm)!=MPI_SUCCESS){free(ref);return 1;}
  /* The primary SCF electron number fixes the common mu. The fine mesh
     uses that same mu; do not impose a second, inconsistent chemical potential. */
  bad=tr_occupations(main,mu);bad|=tr_occupations(aux,mu);
  if(agreed(comm,bad)){free(ref);return 1;}
  bad=tr_project_mesh(comm,root,main,dims,origin,"primary",ref,1,0)||
      tr_project_mesh(comm,root,aux,adims,aorigin,"auxiliary",ref,1,0);
  free(ref);
  if(bad)return 1;
  if(rank==root){
    double np=tr_electrons(main,mu,1),na=tr_electrons(aux,mu,1);
    printf("[cRPA] Numerical TR common mu: old=%.17g new=%.17g delta=%.12e Ha; primary N old=%.15g new=%.15g target=%.15g; auxiliary N old=%.15g new=%.15g\n",
           old_mu,mu,mu-old_mu,old_main,np,electrons,old_aux,na);
    bad=!isfinite(np)||!isfinite(na)||fabs(np-electrons)>64*DBL_EPSILON*fmax(1,electrons);
  }
  return agreed(comm,bad);
}
#endif
