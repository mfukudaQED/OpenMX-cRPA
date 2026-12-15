/* Included only by CRPA_Main.c, after the scalar spatial helpers.
   Full-k spinor sewing and magnetic q-star planning. */
#ifndef CRPA_SPINOR_SYMMETRY_IMPL_H
#define CRPA_SPINOR_SYMMETRY_IMPL_H

void CRPA_SpinRotation(const double O[3][3],int collinear,int anti,dcomplex u[4])
{
  double R[3][3],q[4]={0};
  double det=O[0][0]*(O[1][1]*O[2][2]-O[1][2]*O[2][1])
            -O[0][1]*(O[1][0]*O[2][2]-O[1][2]*O[2][0])
            +O[0][2]*(O[1][0]*O[2][1]-O[1][1]*O[2][0]);
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)R[i][j]=(det<0?-1:1)*O[i][j];
  if(collinear)q[0]=1; /* SOC-off independent spatial rotations. */
  else{
    double t=1+R[0][0]+R[1][1]+R[2][2];
    if(t>1){
      q[0]=0.5*sqrt(t);double s=4*q[0];
      q[1]=(R[2][1]-R[1][2])/s;q[2]=(R[0][2]-R[2][0])/s;q[3]=(R[1][0]-R[0][1])/s;
    }else{
      int i=R[1][1]>R[0][0]?1:0;if(R[2][2]>R[i][i])i=2;
      int j=(i+1)%3,k=(i+2)%3;
      q[i+1]=0.5*sqrt(fmax(0,1+R[i][i]-R[j][j]-R[k][k]));
      double s=4*q[i+1];
      if(s>0){
        q[0]=(R[k][j]-R[j][k])/s;q[j+1]=(R[j][i]+R[i][j])/s;q[k+1]=(R[k][i]+R[i][k])/s;
      }
    }
    double s=hypot(hypot(q[0],q[1]),hypot(q[2],q[3]));
    if(s>0)for(int i=0;i<4;i++)q[i]/=s;
  }
  /* U=q0 I-i q.sigma, column-major. Theta=i sigma_y K. */
  u[0]=(dcomplex){q[0],-q[3]};u[1]=(dcomplex){q[2],-q[1]};
  u[2]=(dcomplex){-q[2],-q[1]};u[3]=(dcomplex){q[0],q[3]};
  if(anti){
    dcomplex a=u[0],b=u[1];
    u[0]=u[2];u[1]=u[3];u[0].r=-u[0].r;u[0].i=-u[0].i;
    u[1].r=-u[1].r;u[1].i=-u[1].i;u[2]=a;u[3]=b;
  }
}
static void spinor_coeff(const CRPA_AORotation *rot,int nao,int nb,const double k[3],
    const int shift[3],const dcomplex spin[4],int anti,const dcomplex *C,dcomplex *out)
{
  int n=2*nao;
  memset(out,0,(size_t)n*nb*sizeof(*out));
  for(int i=0;i<nao;i++){
    double x=0;
    for(int l=0;l<3;l++)x-=k[l]*((double)rot[i].L[l]-(shift?shift[l]:0));
    dcomplex ph=sphase(x);
    for(int h=0;h<7;h++)if(rot[i].dst[h]>=0)
      for(int b=0;b<2;b++)for(int a=0;a<2;a++){
        dcomplex z=smul((dcomplex){ph.r*rot[i].coef[h],ph.i*rot[i].coef[h]},spin[a+2*b]);
        for(int m=0;m<nb;m++){
          dcomplex v=C[i+b*nao+(size_t)m*n];if(anti)v=sconj(v);
          sadd(out+rot[i].dst[h]+a*nao+(size_t)m*n,smul(z,v));
        }
      }
  }
}
static int spin_unitary(const dcomplex *U,int n,dcomplex *scratch)
{
#ifdef CRPA_OPENMX
  const dcomplex one={1,0},zero={0,0};
  cblas_zgemm(CblasColMajor,CblasConjTrans,CblasNoTrans,n,n,n,&one,U,n,U,n,&zero,scratch,n);
  for(int j=0;j<n;j++)for(int i=0;i<n;i++)
    if(!sclose(scratch[i+(size_t)j*n],(dcomplex){i==j,0},1,2*n))return 0;
#else
  (void)scratch;
  for(int j=0;j<n;j++)for(int i=0;i<n;i++){
    dcomplex z={0,0};
    for(int k=0;k<n;k++)sadd(&z,smul(sconj(U[k+(size_t)i*n]),U[k+(size_t)j*n]));
    if(!sclose(z,(dcomplex){i==j,0},1,2*n))return 0;
  }
#endif
  return 1;
}
static int spin_same_phase(const dcomplex *a,const dcomplex *b,int n)
{
  dcomplex s={0,0};size_t nn=(size_t)n*n;
  for(size_t i=0;i<nn;i++)sadd(&s,smul(sconj(a[i]),b[i]));
  double x=hypot(s.r,s.i);if(!(x>0)||!isfinite(x))return 0;
  s.r/=x;s.i/=x;
  for(size_t i=0;i<nn;i++)if(!sclose(b[i],smul(a[i],s),1,2*n))return 0;
  return 1;
}

#define CRPA_TR_CWF_LIMIT 1.0e-10
#ifdef CRPA_OPENMX
/* Set only around the response of an explicitly projected primary mesh. */
static const CRPA_State *spin_projected_primary=NULL;
#endif
/* Compute the singular norm directly from the residual, not I-U^H U:
   the latter loses tiny principal angles by cancellation. Scratch is destroyed. */
static int spin_residual_norm(dcomplex *scratch,int rows,int cols,double limit,double *maximum)
{
#ifdef CRPA_OPENMX
  int m=rows<cols?rows:cols;
  double *sv=malloc((size_t)m*sizeof(*sv)),*superb=malloc((size_t)m*sizeof(*superb));
  lapack_complex_double dummy_u,dummy_v;
  if(!sv||!superb){free(sv);free(superb);return 1;}
  for(size_t i=0;i<(size_t)rows*cols;i++)
    if(!isfinite(scratch[i].r)||!isfinite(scratch[i].i)){free(sv);free(superb);return 1;}
  int info=LAPACKE_zgesvd(LAPACK_COL_MAJOR,'N','N',rows,cols,
       (lapack_complex_double*)scratch,rows,sv,&dummy_u,1,&dummy_v,1,superb);
  double norm=info?INFINITY:sv[0];
  free(sv);free(superb);
  if(!isfinite(norm))return 1;
  *maximum=fmax(*maximum,norm);
  return norm>limit;
#else
  (void)scratch;(void)rows;(void)cols;(void)limit;(void)maximum;return 1;
#endif
}
/* C is the complete S-orthonormal KS basis. Solving with C(k') applies
   C(k')^H S(k'); unitarity certifies the metric and simultaneous spectral
   closure certifies H and the weighted response. */
static int spinor_sewing_checked(const CRPA_State *a,const CRPA_State *b,int anti,int constrained,double kbt,
    dcomplex *lu,dcomplex *rhs,dcomplex *U,int *ip,int report,int check_spectrum,
    const dcomplex *ref,double *stats)
{
  int n=a->nb,nw=a->nw,nrhs=n+2*nw,info=0;
  if(n!=2*a->nao||b->nb!=n||b->nao!=a->nao||b->nw!=nw||
     a->nspinor!=2||b->nspinor!=2||a->collinear!=b->collinear||
     a->weight!=b->weight||!a->C||!a->A||!b->C||!b->A||
     !a->E||!b->E||!a->f||!b->f||!a->df||!b->df||!a->d||!b->d)return 1;
  memcpy(lu,b->C,(size_t)n*n*sizeof(*lu));
  dcomplex *Q=rhs+(size_t)n*n,*T=Q+(size_t)n*nw;
  memcpy(Q,b->A,(size_t)n*nw*sizeof(*Q));
  F77_NAME(zgesv,ZGESV)(&n,&nrhs,lu,&n,ip,rhs,&n,&info);
  if(info){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: KS dual solve INFO=%d\n",info);return 1;}
  if(!spin_unitary(rhs,n,lu)){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: KS metric unitarity\n");return 1;}
  const double eps=64*DBL_EPSILON;
  if(check_spectrum)for(int j=0;j<n;j++)for(int i=0;i<n;i++){
    dcomplex z=rhs[i+(size_t)j*n];double v=hypot(z.r,z.i);
    if(!isfinite(v))return 1;
    if(v<=eps*n)continue;
    if(a->collinear&&(((j<n/2)!=(i<n/2))!=anti))return 1;
    double etol=eps*fmax(1,fmax(fabs(a->E[j]),fabs(b->E[i])));
    /* Propagate the admitted roundoff in energy through the same Fermi
       function, including exponentially small derivatives. */
    double ftol=eps*n+(kbt>0?etol/kbt:0);
    const double dtol=ftol*fmax(DBL_MIN,fmax(fabs(a->df[j]),fabs(b->df[i])));
    const double de=fabs(a->E[j]-b->E[i]),df=fabs(a->f[j]-b->f[i]),
                 ddf=fabs(a->df[j]-b->df[i]),dd=fabs(a->d[j]-b->d[i]);
    if(de>etol||df>ftol||ddf>dtol||(constrained&&!stats&&dd>eps*n)){
      if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: spectral/target closure anti=%d band=%d->%d |B|=%.6e dE=%.12e tolE=%.12e df=%.6e tolF=%.6e ddf=%.6e tolDF=%.6e dd=%.6e tolD=%.6e\n",
              anti,j+1,i+1,v,de,etol,df,ftol,ddf,dtol,dd,eps*n);
      return 1;
    }
  }
  /* The projected weighted diagonal target must still intertwine with B.
     For orthonormal subspaces, ||P-P_TR||_2=sin(theta_max).
     Allow at most twice the admitted CWF error plus existing roundoff;
     test the whole operator, rather than tiny individual B elements. */
  if(stats&&check_spectrum&&constrained){
    for(int j=0;j<n;j++)for(int i=0;i<n;i++){
      double d=b->d[i]-a->d[j];
      dcomplex z=rhs[i+(size_t)j*n];
      lu[i+(size_t)j*n]=(dcomplex){d*z.r,d*z.i};
    }
    if(spin_residual_norm(lu,n,n,2*CRPA_TR_CWF_LIMIT+eps*n,stats+3)){
      if(report)fprintf(stderr,"[cRPA] Numerical TR rejected: weighted target intertwining norm=%.12e\n",stats[3]);
      return 1;
    }
  }
  for(int j=0;j<nw;j++)for(int i=0;i<nw;i++){
    dcomplex z={0,0},s={0,0};
    for(int k=0;k<n;k++){
      sadd(&z,smul(sconj(Q[k+(size_t)i*n]),T[k+(size_t)j*n]));
      sadd(&s,smul(sconj(Q[k+(size_t)i*n]),Q[k+(size_t)j*n]));
    }
    if(!sclose(s,(dcomplex){i==j,0},1,2*n)){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: CWF Gram i=%d j=%d residual=%.6e\n",i+1,j+1,hypot(s.r-(i==j),s.i));return 1;}
    U[i+(size_t)j*nw]=z;
  }
  if(!spin_unitary(U,nw,lu)){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: CWF sewing unitarity\n");return 1;}
  for(int j=0;j<nw;j++)for(int i=0;i<n;i++){
    dcomplex z={0,0};
    for(int k=0;k<nw;k++)sadd(&z,smul(Q[i+(size_t)k*n],U[k+(size_t)j*nw]));
    dcomplex t=T[i+(size_t)j*n];
    if(stats)lu[i+(size_t)j*n]=(dcomplex){t.r-z.r,t.i-z.i};
    else if(!sclose(z,t,1,n+nw)){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: CWF subspace residual band=%d guide=%d residual=%.6e\n",i+1,j+1,hypot(z.r-t.r,z.i-t.i));return 1;}
  }
  if(stats){
    if(spin_residual_norm(lu,n,nw,CRPA_TR_CWF_LIMIT,stats)){
      if(report)fprintf(stderr,"[cRPA] Numerical TR rejected: CWF subspace operator norm=%.12e limit=%.12e\n",stats[0],CRPA_TR_CWF_LIMIT);
      return 1;
    }
    if(ref){
      for(size_t i=0;i<(size_t)nw*nw;i++)lu[i]=(dcomplex){U[i].r-ref[i].r,U[i].i-ref[i].i};
      if(spin_residual_norm(lu,nw,nw,CRPA_TR_CWF_LIMIT,stats+1)){
        if(report)fprintf(stderr,"[cRPA] Numerical TR rejected: constant CWF sewing norm=%.12e limit=%.12e\n",stats[1],CRPA_TR_CWF_LIMIT);
        return 1;
      }
      for(int j=0;j<nw;j++)for(int i=0;i<n;i++){
        dcomplex z=T[i+(size_t)j*n];
        for(int k=0;k<nw;k++){
          dcomplex t=smul(Q[i+(size_t)k*n],ref[k+(size_t)j*nw]);
          z.r-=t.r;z.i-=t.i;
        }
        lu[i+(size_t)j*n]=z;
      }
      if(spin_residual_norm(lu,n,nw,CRPA_TR_CWF_LIMIT,stats+2)){
        if(report)fprintf(stderr,"[cRPA] Numerical TR rejected: fixed sewing residual norm=%.12e limit=%.12e\n",stats[2],CRPA_TR_CWF_LIMIT);
        return 1;
      }
    }
  }
  return 0;
}
int CRPA_SpinorSewing(const CRPA_State *a,const CRPA_State *b,int anti,int constrained,double kbt,
    dcomplex *lu,dcomplex *rhs,dcomplex *U,int *ip)
{
  return spinor_sewing_checked(a,b,anti,constrained,kbt,lu,rhs,U,ip,0,1,NULL,NULL);
}
static int spinor_sewing(const CRPA_State *a,const CRPA_State *b,const CRPA_AORotation *rot,
    const int shift[3],const dcomplex spin[4],int anti,int constrained,double kbt,
    dcomplex *lu,dcomplex *rhs,dcomplex *U,int *ip,int report,const dcomplex *ref,double *stats)
{
  int n=a->nb,nw=a->nw;
  if(n!=2*a->nao||b->nb!=n||b->nw!=nw||!a->C||!a->A)return 1;
  spinor_coeff(rot,a->nao,n,b->k,NULL,spin,anti,a->C,rhs);
  spinor_coeff(rot,a->nao,nw,b->k,shift,spin,anti,a->A,rhs+(size_t)n*(n+nw));
  return spinor_sewing_checked(a,b,anti,constrained,kbt,lu,rhs,U,ip,report,1,ref,stats);
}
static int spinor_electronic(MPI_Comm comm,CRPA_SpatialOp *op,const CRPA_State *s,
    int nk,const int dims[3],const CRPA_AORotation *rot,const int shift[3],
    const dcomplex spin[4],int constrained,double kbt,int report,int numerical)
{
  int rank,nr,bad=0,n=s[0].nb,nw=s[0].nw;
  double stats[4]={0},maxstats[4]={0};
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(n!=2*s[0].nao||n<=0||nw<=0||nw>n||(long long)2*nw*nw>INT_MAX||
     n>INT_MAX-2*nw||(size_t)n>SIZE_MAX/sizeof(dcomplex)/(size_t)(n+2*nw))return 1;
  dcomplex *lu=malloc((size_t)n*n*sizeof(*lu)),*rhs=malloc((size_t)n*(n+2*nw)*sizeof(*rhs)),
           *U=malloc((size_t)nw*nw*sizeof(*U));
  int *ip=malloc((size_t)n*sizeof(*ip)),*seen=calloc((size_t)nk,sizeof(*seen));
  op->U=malloc((size_t)nw*nw*sizeof(*op->U));op->kmap=malloc((size_t)nk*sizeof(*op->kmap));
  bad=!lu||!rhs||!U||!ip||!seen||!op->U||!op->kmap;
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int k=0;k<nk;k++){
    int j=spatial_kindex(op,dims,s[0].k,s[k].k);
    if(j<0||seen[j]){if(report&&rank==0)fprintf(stderr,"[cRPA] Spinor TR rejected: k mesh bijection at k=%d\n",k);bad=1;break;}seen[j]=1;op->kmap[k]=j;
  }
  if(agreed(comm,bad)){bad=1;goto done;}
  /* Cheap rejection at the first k before checking the entire mesh. */
  if(rank==0){
    bad=spinor_sewing(s,s+op->kmap[0],rot,shift,spin,op->antiunitary,constrained,kbt,lu,rhs,op->U,ip,report,NULL,numerical?stats:NULL);
    if(bad&&report)fprintf(stderr,"[cRPA] Spinor sewing rejected at k index 0 -> %d\n",op->kmap[0]);
  }
  if(MPI_Bcast(&bad,1,MPI_INT,0,comm)!=MPI_SUCCESS||bad){bad=1;goto done;}
  if(MPI_Bcast(op->U,2*nw*nw,MPI_DOUBLE,0,comm)!=MPI_SUCCESS){bad=1;goto done;}
  for(long long k=rank;k<nk&&!bad;k+=nr){
    if(k==0)continue;
    bad=spinor_sewing(s+k,s+op->kmap[k],rot,shift,spin,op->antiunitary,constrained,kbt,lu,rhs,U,ip,report,numerical?op->U:NULL,numerical?stats:NULL);
    if(bad&&report)fprintf(stderr,"[cRPA] Spinor sewing rejected at k index %lld -> %d\n",k,op->kmap[k]);
    /* An arbitrary k-dependent scalar phase is NOT safe for the coherent
       CWF form-factor sum. Only the known common lattice shift was removed. */
    if(!bad&&!numerical)for(size_t j=0;j<(size_t)nw*nw;j++)
      if(!sclose(U[j],op->U[j],1,2*nw)){if(report)fprintf(stderr,"[cRPA] Spinor sewing rejected: k-dependent CWF sewing at k=%lld, residual=%.6e\n",k,hypot(U[j].r-op->U[j].r,U[j].i-op->U[j].i));bad=1;break;}
  }
  bad=agreed(comm,bad);
  if(numerical&&!bad){
    bad=MPI_Reduce(stats,maxstats,4,MPI_DOUBLE,MPI_MAX,0,comm)!=MPI_SUCCESS;
    if(rank==0&&!bad)printf("[cRPA] Numerical TR q-star CWF: subspace=%.12e constant=%.12e fixed=%.12e target=%.12e\n",
       maxstats[0],maxstats[1],maxstats[2],maxstats[3]);
    bad=agreed(comm,bad);
  }
 done:
  free(lu);free(rhs);free(U);free(ip);free(seen);
  if(bad){free(op->U);free(op->kmap);op->U=NULL;op->kmap=NULL;}
  return bad;
}

/* Close a subgroup of certified operations. The spin representation is
   projective; a common phase cancels from the charge tensor. Index zero
   denotes the identity. Q contains the antiunitary sign already. */
static int spin_product(const CRPA_Spatial *sp,int i,int j,const double b[3][3],
    dcomplex *tmp,dcomplex *ident)
{
  if(!i)return j;if(!j)return i;
  const CRPA_SpatialOp *a=sp->op+i-1,*c=sp->op+j-1;
  int Q[3][3]={{0}},anti=a->antiunitary^c->antiunitary,n=sp->nw;
  double t[3];
  for(int l=0;l<3;l++){
    t[l]=a->t[l];
    for(int h=0;h<3;h++)t[l]+=(a->antiunitary?-1:1)*a->O[l][h]*c->t[h];
    for(int m=0;m<3;m++){
      long long x=0;for(int h=0;h<3;h++)x+=(long long)a->Q[l][h]*c->Q[h][m];
      if(x<INT_MIN||x>INT_MAX)return -1;Q[l][m]=(int)x;
    }
  }
  for(int y=0;y<n;y++)for(int x=0;x<n;x++){
    dcomplex z={0,0};
    for(int h=0;h<n;h++){
      dcomplex v=c->U[h+(size_t)y*n];if(a->antiunitary)v=sconj(v);
      sadd(&z,smul(a->U[x+(size_t)h*n],v));
    }
    tmp[x+(size_t)y*n]=z;
  }
  for(int h=0;h<=sp->n;h++){
    const CRPA_SpatialOp *g=h?sp->op+h-1:NULL;
    if(anti!=(g?g->antiunitary:0))continue;
    int ok=1;double dt[3];
    for(int l=0;l<3;l++){
      dt[l]=t[l]-(g?g->t[l]:0);
      for(int m=0;m<3;m++)if(Q[l][m]!=(g?g->Q[l][m]:(l==m)))ok=0;
    }
    for(int l=0;l<3&&ok;l++){int z;if(sgeom_integer(sdot(dt,b[l])/(2*acos(-1.0)),&z))ok=0;}
    if(ok&&spin_same_phase(g?g->U:ident,tmp,n))return h;
  }
  return -1;
}
static int spin_subgroup(CRPA_Spatial *sp,const double b[3][3],int require_tr)
{
  int n=sp->n+1,nw=sp->nw;
  int prod[97][97],keep[97]={1},trial[97];
  dcomplex *tmp=malloc((size_t)nw*nw*sizeof(*tmp)),*ident=calloc((size_t)nw*nw,sizeof(*ident));
  if(!tmp||!ident||n>97){free(tmp);free(ident);return 1;}
  for(int i=0;i<nw;i++)ident[i+(size_t)i*nw].r=1;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)prod[i][j]=spin_product(sp,i,j,b,tmp,ident);
  free(tmp);free(ident);
  for(int seed=1;seed<n;seed++)if(!keep[seed]){
    memcpy(trial,keep,sizeof(keep));trial[seed]=1;
    int ok=1,changed=1;
    while(ok&&changed){
      changed=0;
      for(int i=0;i<n&&ok;i++)if(trial[i])for(int j=0;j<n;j++)if(trial[j]){
        int k=prod[i][j];if(k<0){ok=0;break;}
        if(!trial[k]){trial[k]=1;changed=1;}
      }
    }
    if(ok)memcpy(keep,trial,sizeof(keep));
  }
  int count=0,has_tr=0;
  for(int i=1;i<n;i++){
    CRPA_SpatialOp *op=sp->op+i-1;
    if(keep[i]){has_tr|=op->antiunitary;sp->op[count++]=*op;}
    else{free(op->U);free(op->kmap);}
  }
  sp->n=count;
  return require_tr&&!has_tr;
}
static int spinor_spatial_create(MPI_Comm comm,const CRPA_Options *opt,const CRPA_State *s,
    const int dims[3],const CRPA_AO *ao,int nao,const double a[3][3],const double b[3][3],
    const CRPA_EwaldOptions *e,CRPA_Spatial *out)
{
  int rank,nlat=0,np=0,bad=0,numerical=0;
#ifdef CRPA_OPENMX
  numerical=opt->symmetry==CRPA_SYMMETRY_TR&&s==spin_projected_primary;
#endif
  MPI_Comm_rank(comm,&rank);
  if(!dims||!e->table||nao<=0||nao>INT_MAX/2||s[0].nb!=2*nao||e->ft_nphi<=0)return 1;
  CRPA_SpatialOp lattice[48]={{0}};
  CRPA_Pair *pair=NULL;CRPA_AORotation *rot=malloc((size_t)nao*sizeof(*rot));
  out->nw=opt->nw;out->nk=opt->nk;out->op=calloc(96,sizeof(*out->op));
  bad=!rot||!out->op||CRPA_BuildPairs(nao,ao,a,b,&np,&pair)||
      (opt->symmetry!=CRPA_SYMMETRY_TR&&spatial_lattice(a,b,lattice+1,&nlat));
  if(agreed(comm,bad)){bad=1;goto done;}
  for(int i=0;i<3;i++)lattice[0].O[i][i]=1;
  nlat++;
  if(opt->symmetry==CRPA_SYMMETRY_TR)nlat=1;
  for(int h=0;h<nlat;h++){
    double H[4][7][7];CRPA_SpatialOp geom=lattice[h];
    int invalid=spatial_harmonics(&geom,e->ft_nphi,H);
    /* Keep the ordinary reciprocal table identical to none. Accept only
       operations preserving its actual angular quadrature. */
    if(!invalid&&h&&!CRPA_AngularClosed(e,geom.O))invalid=1;
    if(agreed(comm,invalid))continue;
    for(int anti=0;anti<2;anti++){
      if(!h&&!anti)continue;
      for(int target=0;target<nao;target++)if(ao[target].orb==0&&ao[target].species==ao[0].species){
        if(!h&&target!=0)continue;
        CRPA_SpatialOp op=geom;int shift[3]={0},D[3][3];dcomplex spin[4];
        invalid=spatial_geometry(ao,nao,a,b,&op,H,target,rot,shift,D,1);
        if(agreed(comm,invalid)){if(rank==opt->root&&opt->symmetry==CRPA_SYMMETRY_TR)fprintf(stderr,"[cRPA] Spinor TR rejected: AO geometry\n");continue;}
        if(spatial_pairs(comm,&op,rot,D,a,b,np,pair,e->table)){if(rank==opt->root&&opt->symmetry==CRPA_SYMMETRY_TR)fprintf(stderr,"[cRPA] Spinor TR rejected: pair geometry\n");continue;}
        CRPA_SpinRotation(op.O,s[0].collinear,anti,spin);
        op.antiunitary=anti;
        if(anti)for(int l=0;l<3;l++)for(int m=0;m<3;m++){
          op.Q[l][m]=-op.Q[l][m];op.O[l][m]=-op.O[l][m];
        }
        if(spinor_electronic(comm,&op,s,opt->nk,dims,rot,shift,spin,opt->constrained,opt->kbt,opt->symmetry==CRPA_SYMMETRY_TR,numerical))continue;
        out->op[out->n++]=op;break;
      }
    }
  }
  bad=spin_subgroup(out,b,opt->symmetry==CRPA_SYMMETRY_TR);
  if(agreed(comm,bad)){if(rank==opt->root&&opt->symmetry==CRPA_SYMMETRY_TR)fprintf(stderr,"[cRPA] Spinor TR rejected: no closed subgroup containing pure TR\n");bad=1;goto done;}
  if(rank==opt->root){
    int anti=0;for(int i=0;i<out->n;i++)anti+=out->op[i].antiunitary;
    printf("[cRPA] Certified spinor subgroup: %d unitary (including identity), %d antiunitary\n",out->n-anti+1,anti);
  }
 done:
  free(pair);free(rot);if(bad)spatial_free(out);return bad;
}
#endif
