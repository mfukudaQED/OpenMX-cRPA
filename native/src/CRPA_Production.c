#include "CRPA_Production.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>

#define HA_EV 27.211386245988
static int agreed(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

void CRPA_RunInputFree(CRPA_RunInput *in)
{
  if(in){free(in->frequency);free(in->R);memset(in,0,sizeof(*in));}
}
static int crpa_parse_int(const char *s,int *out)
{
  char *end;errno=0;long v=strtol(s,&end,10);
  if(errno||end==s||*end||v<INT_MIN||v>INT_MAX)return 1;
  *out=(int)v;return 0;
}
static int real_value(const char *s,double *out)
{
  char *end;errno=0;double v=strtod(s,&end);
  if(errno||end==s||*end||!isfinite(v))return 1;
  *out=v;return 0;
}

/* A deliberately small line-oriented reader; the upstream Input_std
   adapter can populate the same structure without a sidecar. */
static int read_input(const char *path,CRPA_RunInput *in)
{
  FILE *fp=path?fopen(path,"r"):NULL;
  char line[1024],*t[6];
  unsigned seen=0;
  int bad=0,lineno=0,weighted=0;
  enum { CALC=1,MODE=2,SUB=4,NB=8,Q=16,SPLIT=32,GRID=64,
         EWALD=128,CUT=256,CHOL=512,BLOCK=1024,SOLVER=2048,
         TILE=4096,GROUP=8192,CACHE=16384,METHOD=32768,GCUT=65536,FACTOR=131072,FTGRID=262144,LMAX=524288,DK=1048576,SYM=2097152,EPSCUT=4194304 };
  if(!fp){fprintf(stderr,"CRPA: cannot read input %s\n",path?path:"(null)");return 1;}
  in->block=32;in->frequency_tile=1;in->ngroups=1;in->symmetry=CRPA_SYMMETRY_AUTO;
  while(fgets(line,sizeof(line),fp)){
    int n=0,bit=0,v=0;char *s;
    lineno++;
    if(!strchr(line,'\n')&&!feof(fp)){bad=1;break;}
    s=strchr(line,'#');if(s)*s=0;
    s=strtok(line," \t\r\n");
    while(s&&n<6){t[n++]=s;s=strtok(NULL," \t\r\n");}
    if(s){bad=1;break;}
    if(!n)continue;
    if(!strcmp(t[0],"CRPA.Calc")&&n==2){
      bit=CALC;
      if(!strcmp(t[1],"on"))in->enabled=1;
      else if(strcmp(t[1],"off"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Mode")&&n==2){
      bit=MODE;
      if(!strcmp(t[1],"RPA"))in->mode=0;
      else if(!strcmp(t[1],"cRPA"))in->mode=1;
      else bad=1;
    }else if(!strcmp(t[0],"CRPA.Subspace.Method")&&n==2){
      bit=SUB;weighted=!strcmp(t[1],"weighted");
      if(!weighted)bad=1; /* No unapproved mixed-band prescription. */
    }else if(!strcmp(t[0],"CRPA.Symmetry")&&n==2){
      bit=SYM;
      if(!strcmp(t[1],"auto"))in->symmetry=CRPA_SYMMETRY_AUTO;
      else if(!strcmp(t[1],"covariant"))in->symmetry=CRPA_SYMMETRY_COVARIANT;
      else if(!strcmp(t[1],"time_reversal_only"))in->symmetry=CRPA_SYMMETRY_TR;
      else if(!strcmp(t[1],"none"))in->symmetry=CRPA_SYMMETRY_NONE;
      else bad=1;
    }else if(!strcmp(t[0],"CRPA.Num.Bands")&&n==2){
      bit=NB;bad=crpa_parse_int(t[1],&in->nb);
    }else if(!strcmp(t[0],"CRPA.Qgrid")&&n==4){
      bit=Q;for(int l=0;l<3;l++)bad|=crpa_parse_int(t[l+1],in->qdims+l);
    }else if(!strcmp(t[0],"CRPA.Qzero.Split")&&n==4){
      bit=SPLIT;for(int l=0;l<3;l++)bad|=crpa_parse_int(t[l+1],in->split+l);
    }else if(!strcmp(t[0],"CRPA.Coulomb.Grid")&&n==4){
      bit=GRID;bad=crpa_parse_int(t[1],&in->ewald.nrad)|crpa_parse_int(t[2],&in->ewald.npolar)|
        crpa_parse_int(t[3],&in->ewald.nazimuth);
    }else if(!strcmp(t[0],"CRPA.Coulomb.Ewald")&&n==4){
      bit=EWALD;bad=real_value(t[1],&in->ewald.eta)|real_value(t[2],&in->ewald.rcut)|
        real_value(t[3],&in->ewald.gcut);
    }else if(!strcmp(t[0],"CRPA.Coulomb.Method")&&n==2){
      bit=METHOD;
      if(!strcmp(t[1],"reciprocal"))in->ewald.reciprocal=1;
      else if(strcmp(t[1],"ewald"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Coulomb.Cutoff.Ry")&&n==2){
      bit=GCUT;bad=real_value(t[1],&in->ewald.cutoff_ry);
    }else if(!strcmp(t[0],"CRPA.Dielectric.Cutoff.Ry")&&n==2){
      bit=EPSCUT;bad=real_value(t[1],&in->ewald.dielectric_cutoff_ry);
      if(in->ewald.dielectric_cutoff_ry<=0)bad=1;
    }else if(!strcmp(t[0],"CRPA.Coulomb.Factor")&&n==2){
      bit=FACTOR;
      if(!strcmp(t[1],"cholesky"))in->ewald.reciprocal_cholesky=1;
      else if(strcmp(t[1],"direct"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Coulomb.Fourier.Grid")&&n==4){
      bit=FTGRID;bad=crpa_parse_int(t[1],&in->ewald.ft_nr)|crpa_parse_int(t[2],&in->ewald.ft_nu)|crpa_parse_int(t[3],&in->ewald.ft_nphi);
    }else if(!strcmp(t[0],"CRPA.Coulomb.Fourier.Lmax")&&n==2){
      bit=LMAX;bad=crpa_parse_int(t[1],&in->ewald.lmax);
    }else if(!strcmp(t[0],"CRPA.Coulomb.Fourier.DK")&&n==2){
      bit=DK;bad=real_value(t[1],&in->ewald.dk);
    }else if(!strcmp(t[0],"CRPA.Product.Tolerance")&&n==2){
      bit=CUT;bad=real_value(t[1],&in->cutoff);
    }else if(!strcmp(t[0],"CRPA.Product.CholeskyTrace")&&n==2){
      bit=CHOL;bad=real_value(t[1],&in->chol_trace_tol);
    }else if(!strcmp(t[0],"CRPA.Transition.Block")&&n==2){
      bit=BLOCK;bad=crpa_parse_int(t[1],&in->block);
    }else if(!strcmp(t[0],"CRPA.Solver.Block")&&n==2){
      bit=SOLVER;bad=crpa_parse_int(t[1],&in->solver_block);
    }else if(!strcmp(t[0],"CRPA.Frequency.Tile")&&n==2){
      bit=TILE;bad=crpa_parse_int(t[1],&in->frequency_tile);
    }else if(!strcmp(t[0],"CRPA.Qgroups")&&n==2){
      bit=GROUP;bad=crpa_parse_int(t[1],&in->ngroups);
    }else if(!strcmp(t[0],"CRPA.Cache.MiB")&&n==2){
      bit=CACHE;bad=crpa_parse_int(t[1],&v)||v<0||(size_t)v>SIZE_MAX/1048576;
      if(!bad)in->cache_bytes=(size_t)v*1048576;
    }else if(!strcmp(t[0],"CRPA.Frequency")&&n==3){
      dcomplex z;
      bad=real_value(t[1],&z.r)|real_value(t[2],&z.i);
      if(bad||z.i<0||in->nfreq>=INT_MAX/2||
         (size_t)(in->nfreq+1)>SIZE_MAX/sizeof(z)){bad=1;break;}
      dcomplex *f=realloc(in->frequency,(size_t)(in->nfreq+1)*sizeof(z));
      if(!f){bad=1;break;}
      in->frequency=f;z.r/=HA_EV;z.i/=HA_EV;f[in->nfreq++]=z;
    }else if(!strcmp(t[0],"CRPA.R")&&n==4){
      int r[3];for(int l=0;l<3;l++)bad|=crpa_parse_int(t[l+1],r+l);
      if(bad||in->nR>=INT_MAX/3||(size_t)(in->nR+1)>SIZE_MAX/sizeof(r)){bad=1;break;}
      int (*rr)[3]=realloc(in->R,(size_t)(in->nR+1)*sizeof(r));
      if(!rr){bad=1;break;}
      in->R=rr;memcpy(rr[in->nR++],r,sizeof(r));
    }else bad=1;
    if(bit&&(seen&(unsigned)bit))bad=1;
    seen|=(unsigned)bit;
    if(bad)break;
  }
  if(ferror(fp))bad=1;
  if(fclose(fp))bad=1;
  if(!bad&&in->enabled){
    unsigned required=MODE|NB|Q|SPLIT|CUT;
    unsigned ft=GCUT|FACTOR|FTGRID|LMAX|DK;
    required|=in->ewald.reciprocal?ft:GRID|EWALD;
    bad=(seen&required)!=required||(in->mode==1&&!weighted)||
       in->nb<=0||in->nfreq<=0||in->nR<=0||
       (!in->ewald.reciprocal&&(in->ewald.nrad<2||in->ewald.npolar<2||in->ewald.nazimuth<2||
        in->ewald.eta<=0||in->ewald.rcut<=0||in->ewald.gcut<=0||(seen&ft)))||
       (in->ewald.reciprocal&&(in->solver_block<=0||in->ewald.cutoff_ry<=0||
        in->ewald.dk<=0||in->ewald.lmax<0||in->ewald.lmax>16||
        in->ewald.ft_nr<2||in->ewald.ft_nu<=in->ewald.lmax||
        in->ewald.ft_nphi<2*in->ewald.lmax+1||
        (in->ewald.reciprocal_cholesky&&in->chol_trace_tol<=0)))||
       in->cutoff<0||in->chol_trace_tol<0||in->solver_block<0||
       in->block<=0||in->frequency_tile<=0||in->ngroups<=0||
       (in->chol_trace_tol>0&&(in->solver_block<=0||in->cutoff<=0||
                              in->chol_trace_tol>in->cutoff));
    if(seen&EPSCUT){
      double ec=in->ewald.dielectric_cutoff_ry;
      int invalid=!in->ewald.reciprocal||ec>in->ewald.cutoff_ry;
      if(ec<in->ewald.cutoff_ry){
        invalid|=in->ewald.reciprocal_cholesky;
        for(int iw=0;iw<in->nfreq;iw++)
          if(in->frequency[iw].r!=0||in->frequency[iw].i!=0)invalid=1;
      }
      if(invalid){
        fprintf(stderr,"CRPA: dielectric cutoff must not exceed reciprocal Coulomb cutoff; reduced cutoff requires static reciprocal direct\n");
        bad=1;
      }
    }
    for(int l=0;l<3;l++)if(in->qdims[l]<=0||in->split[l]<=0||in->split[l]%2)bad=1;
  }
  if(bad)fprintf(stderr,"CRPA: invalid or incomplete input %s near line %d\n",path,lineno);
  return bad;
}

int CRPA_RunInputRead(MPI_Comm comm,int root,const char *path,CRPA_RunInput *out)
{
  CRPA_RunInput in={0};
  int rank,nr,bad;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(agreed(comm,!out||root<0||root>=nr))return 1;
  bad=rank==root?read_input(path,&in):0;
  if(agreed(comm,bad))goto fail;
  /* Only the plain scalar prefix is transmitted, never process pointers.
     The OpenMX MPI job has a common executable and native ABI. */
  if(MPI_Bcast(&in,(int)offsetof(CRPA_RunInput,frequency),MPI_BYTE,root,comm)!=MPI_SUCCESS)goto fail;
  if(rank!=root){
    if(in.nfreq)in.frequency=malloc((size_t)in.nfreq*sizeof(*in.frequency));
    if(in.nR)in.R=malloc((size_t)in.nR*sizeof(*in.R));
  }
  if(agreed(comm,(in.nfreq&&!in.frequency)||(in.nR&&!in.R)))goto fail;
  if(in.nfreq&&MPI_Bcast(in.frequency,2*in.nfreq,MPI_DOUBLE,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.nR&&MPI_Bcast(in.R,3*in.nR,MPI_INT,root,comm)!=MPI_SUCCESS)goto fail;
  *out=in;return 0;
fail:
  CRPA_RunInputFree(&in);return 1;
}

void CRPA_ProductionFree(CRPA_Production *run)
{
  if(run){CRPA_CaptureFree(&run->primary);CRPA_CaptureFree(&run->auxiliary);memset(run,0,sizeof(*run));}
}
int CRPA_ProductionPrepare(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run)
{
  CRPA_Production p={0};int nr,bad;
  MPI_Comm_size(comm,&nr);
  bad=!in||!run;
  if(agreed(comm,bad))return 1;
  p.active=-1;
  if(!in->enabled){*run=p;return 0;}
  bad=!kdims||!origin||nao<=0||min_band!=1||max_band!=in->nb||
      max_band>nao||nw<=0||nw>max_band||in->ngroups>nr;
  if(!bad)bad=CRPA_GammaPlanA(kdims,in->qdims,in->split,&p.plan);
  if(!bad)for(int l=0;l<3;l++){
    if(!isfinite(origin[l])){bad=1;break;}
    p.origin[0][l]=origin[l];
    /* Congruent origin on the fine grid, containing every primary k. */
    p.origin[1][l]=remainder(origin[l],1.0/p.plan.auxdims[l]);
  }
  if(agreed(comm,bad))return 1;
  p.nao=nao;p.nb=max_band;p.nw=nw;*run=p;return 0;
}
int CRPA_ProductionBegin(MPI_Comm comm,CRPA_Production *run,int stage)
{
  int bad=!run||stage<0||stage>1;
  if(!bad)bad=run->active!=-1||run->completed!=stage||run->nao<=0;
  if(agreed(comm,bad))return 1;
  CRPA_Capture *c=stage?&run->auxiliary:&run->primary;
  int nk=stage?run->plan.naux:run->plan.nk;
  bad=CRPA_CaptureAllocShared(comm,nk,run->nao,run->nb,run->nw,c);
  if(agreed(comm,bad)){CRPA_CaptureFree(c);return 1;}
  run->active=stage;return 0;
}
int CRPA_ProductionK(CRPA_Production *run,int leader,const double k[3],
     const double *E,int multiplicity,CRPA_LocalMatrix C,CRPA_LocalMatrix A,
     CRPA_LocalMatrix U)
{
  if(!run||run->active<0||run->active>1)return 1;
  int stage=run->active;
  return CRPA_CaptureMeshK(stage?&run->auxiliary:&run->primary,
       stage?run->plan.auxdims:run->plan.kdims,run->origin[stage],
       leader,k,E,multiplicity,C,A,U);
}
int CRPA_ProductionFinish(MPI_Comm comm,CRPA_Production *run,double mu,double beta)
{
  int bad=!run||run->active<0||run->active>1||!isfinite(mu)||!isfinite(beta)||beta<=0;
  if(!bad&&run->active==1)
    bad=!run->primary.finished||mu!=run->primary.mu||1.0/beta!=run->primary.kbt;
  if(agreed(comm,bad))return 1;
  CRPA_Capture *c=run->active?&run->auxiliary:&run->primary;
  if(CRPA_CaptureFinish(comm,c,mu,beta))return 1;
  run->completed++;run->active=-1;return 0;
}

static int output_size(const CRPA_RunInput *in,const CRPA_Production *run,size_t *n)
{
  if(!in||!run||in->nR<=0||in->nfreq<=0||run->nw<=0||run->nw>46340)return 1;
  size_t nf=(size_t)run->nw*run->nw;
  if(nf>SIZE_MAX/nf/(size_t)in->nR/(size_t)in->nfreq/sizeof(dcomplex))return 1;
  *n=nf*nf*(size_t)in->nR*in->nfreq;return 0;
}

int CRPA_WriteInteractions(const char *path,const CRPA_RunInput *in,
     const CRPA_Production *run,const CRPA_CWFInfo *info,
     const dcomplex *bare,const dcomplex *screened,double capture_seconds,
     double calculation_seconds)
{
  size_t n;
  if(!path||!info||!bare||!screened||output_size(in,run,&n)||
     run->completed!=2||!run->primary.finished||!run->auxiliary.finished||
     !isfinite(capture_seconds)||capture_seconds<0||
     !isfinite(calculation_seconds)||calculation_seconds<0)return 1;
  for(int i=0;i<run->nw;i++){
    if(!info[i].label||!info[i].label[0]||strpbrk(info[i].label,"\r\n\t"))return 1;
    for(int l=0;l<3;l++)if(!isfinite(info[i].center[l]))return 1;
  }
  for(size_t i=0;i<n;i++)
    if(!isfinite(bare[i].r)||!isfinite(bare[i].i)||
       !isfinite(screened[i].r)||!isfinite(screened[i].i))return 1;
  FILE *fp=fopen(path,"wx");
  if(!fp){fprintf(stderr,"CRPA: cannot create %s\n",path);return 1;}
  const CRPA_GammaPlan *p=&run->plan;
  const CRPA_EwaldOptions *e=&in->ewald;
  fprintf(fp,"# response_symmetry_requested=%s\n",in->symmetry==CRPA_SYMMETRY_COVARIANT?"covariant":in->symmetry==CRPA_SYMMETRY_AUTO?"auto":in->symmetry==CRPA_SYMMETRY_TR?"time_reversal_only":"none");
  fprintf(fp,"# OpenMX native cRPA Phase 2; full complex U_abcd(R,z)\n");
  fprintf(fp,"# mode=%s subspace=%s gamma=midpoint_A nb=%d nw=%d nao=%d mu_Ha=%.17g kBT_Ha=%.17g\n",
      in->mode?"cRPA":"RPA",in->mode?"weighted":"none",run->nb,run->nw,run->nao,
      run->primary.mu,run->primary.kbt);
  fprintf(fp,"# k=%d %d %d q=%d %d %d gamma_split=%d %d %d aux=%d %d %d\n",
      p->kdims[0],p->kdims[1],p->kdims[2],p->qdims[0],p->qdims[1],p->qdims[2],
      p->split[0],p->split[1],p->split[2],p->auxdims[0],p->auxdims[1],p->auxdims[2]);
  if(e->reciprocal)fprintf(fp,"# Coulomb reciprocal factor=%s cutoff_Ry=%.17g Lmax=%d grid=%d %d %d DK=%.17g bohr^-1\n",
       e->reciprocal_cholesky?"cholesky":"direct",e->cutoff_ry,e->lmax,e->ft_nr,e->ft_nu,e->ft_nphi,e->dk);
  else fprintf(fp,"# Ewald grid=%d %d %d eta_bohr^-1=%.17g rcut_bohr=%.17g gcut_bohr^-1=%.17g\n",
      e->nrad,e->npolar,e->nazimuth,e->eta,e->rcut,e->gcut);
  if(e->reciprocal&&e->dielectric_cutoff_ry>0)
    fprintf(fp,"# dielectric_cutoff_Ry=%.17g dielectric_approximation=%s\n",e->dielectric_cutoff_ry,
            e->dielectric_cutoff_ry<e->cutoff_ry?"low_G_screening":"full");
  fprintf(fp,"# cutoff_Ha=%.17g chol_trace_Ha=%.17g qgroups=%d solver_block=%d capture_s=%.9g calculation_s=%.9g\n",
      in->cutoff,in->chol_trace_tol,in->ngroups,in->solver_block,capture_seconds,calculation_seconds);
  for(int i=0;i<run->nw;i++)
    fprintf(fp,"# CWF %d %s %.17g %.17g %.17g label=%s\n",i+1,
      info[i].guide_center?"guide_center_bohr":"center_bohr",
      info[i].center[0],info[i].center[1],info[i].center[2],info[i].label);
  fprintf(fp,"# R1 R2 R3 a b c d z_real_eV z_imag_eV bare_re_Ha bare_im_Ha screened_re_Ha screened_im_Ha bare_re_eV bare_im_eV screened_re_eV screened_im_eV kind\n");
  int nw=run->nw;size_t nf=(size_t)nw*nw,n4=nf*nf;
  for(int ir=0;ir<in->nR;ir++)for(int iw=0;iw<in->nfreq;iw++){
    const int *R=in->R[ir];int onsite=!(R[0]||R[1]||R[2]);
    size_t off=((size_t)ir*in->nfreq+iw)*n4;
    for(int d=0;d<nw;d++)for(int b=0;b<nw;b++)
      for(int a=0;a<nw;a++)for(int c=0;c<nw;c++){
        size_t ix=off+c+(size_t)nw*a+nf*(b+(size_t)nw*d);
        dcomplex v=bare[ix],w=screened[ix];
        const char *kind="tensor";
        if(a==c&&b==d)kind=onsite?(a==b?"U":"Uprime"):"V";
        else if(onsite&&a==d&&b==c)kind="J";
        fprintf(fp,"%d %d %d %d %d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %s\n",
          R[0],R[1],R[2],a+1,b+1,c+1,d+1,in->frequency[iw].r*HA_EV,in->frequency[iw].i*HA_EV,
          v.r,v.i,w.r,w.i,v.r*HA_EV,v.i*HA_EV,w.r*HA_EV,w.i*HA_EV,kind);
      }
  }
  int bad=ferror(fp);
  if(!bad&&fprintf(fp,"# CRPA_COMPLETE\n")<0)bad=1;
  if(fclose(fp))bad=1;
  return bad;
}

#ifdef CRPA_OPENMX
int CRPA_OpenMXProductionRun(MPI_Comm comm,int root,const CRPA_RunInput *in,
     const CRPA_Production *run,const int *MP,const CRPA_CWFInfo *info,
     const char *path,double capture_seconds)
{
  int rank,nr,bad=0;size_t n=0;
  dcomplex *bare=NULL,*screened=NULL;
  CRPA_Options o={0};
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(agreed(comm,!in||root<0||root>=nr))return 1;
  if(!in->enabled)return 0;
  bad=!run||run->completed!=2||!MP||output_size(in,run,&n)||
      (rank==root&&(!path||!info));
  if(!bad&&rank==root){
    bare=malloc(n*sizeof(*bare));screened=malloc(n*sizeof(*screened));bad=!bare||!screened;
  }
  if(agreed(comm,bad)){free(bare);free(screened);return 1;}
  o.root=root;o.nk=run->plan.nk;o.nw=run->nw;o.block=in->block;
  o.solver_block=in->solver_block;o.frequency_tile=in->frequency_tile;
  o.constrained=in->mode;o.kbt=run->primary.kbt;o.chol_trace_tol=in->chol_trace_tol;o.symmetry=in->symmetry;
  double start=MPI_Wtime(),elapsed=0;
  bad=CRPA_OpenMXCapturedBZ(comm,o,&run->plan,&run->primary,&run->auxiliary,MP,
        in->nR,(const int (*)[3])in->R,in->ngroups,in->cache_bytes,&in->ewald,
        in->cutoff,in->nfreq,in->frequency,bare,screened);
  double local=MPI_Wtime()-start;
  if(MPI_Reduce(&local,&elapsed,1,MPI_DOUBLE,MPI_MAX,root,comm)!=MPI_SUCCESS)bad=1;
  if(!agreed(comm,bad)){
    if(rank==root)bad=CRPA_WriteInteractions(path,in,run,info,bare,screened,capture_seconds,elapsed);
  }else bad=1;
  free(bare);free(screened);
  return agreed(comm,bad);
}
#endif
