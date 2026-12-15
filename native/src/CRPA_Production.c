#include "CRPA_Production.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>

#define HA_EV 27.211386245988
#define BOHR_ANG 0.529177210903
enum { OUTPUT_EXPLICIT=0, OUTPUT_HUBBARD, OUTPUT_ONSITE, OUTPUT_DISTANCE };
static int agreed(MPI_Comm comm,int bad)
{
  int all=1;
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)return 1;
  return all;
}

void CRPA_RunInputFree(CRPA_RunInput *in)
{
  if(in){free(in->frequency);free(in->R);free(in->output);free(in->guide_terms);free(in->guide_centers);free(in->target);memset(in,0,sizeof(*in));}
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

static int target_order(const void *a,const void *b)
{
  int x=*(const int*)a,y=*(const int*)b;
  return (x>y)-(x<y);
}

/* Dense file order is d, b, a, c, with c varying fastest. */
static int output_order(const void *x,const void *y)
{
  const int *a=x,*b=y;
  const int order[4]={3,1,0,2};
  for(int i=0;i<4;i++){
    int k=order[i];
    if(a[k]!=b[k])return a[k]<b[k]?-1:1;
  }
  return 0;
}

/* A deliberately small line-oriented reader; the upstream Input_std
   adapter can populate the same structure without a sidecar. */
static int read_input(const char *path,CRPA_RunInput *in)
{
  FILE *fp=path?fopen(path,"r"):NULL;
  char line[1024],*t[10];
  unsigned seen=0;
  int bad=0,lineno=0,weighted=0;
  enum { CALC=1,MODE=2,SUB=4,NB=8,Q=16,SPLIT=32,GRID=64,
         EWALD=128,CUT=256,CHOL=512,BLOCK=1024,SOLVER=2048,
         TILE=4096,GROUP=8192,CACHE=16384,METHOD=32768,GCUT=65536,FACTOR=131072,FTGRID=262144,LMAX=524288,DK=1048576,SYM=2097152,EPSCUT=4194304,OUTMODE=8388608,
          OUTPRESET=16777216,OUTDIST=33554432,AUXC=67108864,TRPROJ=134217728,TARGET_WINDOW=268435456, OVERLAP_CHECK=536870912, TIMING_DETAIL=1073741824 };
  if(!fp){fprintf(stderr,"CRPA: cannot read input %s\n",path?path:"(null)");return 1;}
  in->block=32;in->frequency_tile=1;in->ngroups=1;in->symmetry=CRPA_SYMMETRY_AUTO;
  while(fgets(line,sizeof(line),fp)){
    int n=0,bit=0,v=0;char *s;
    lineno++;
    if(!strchr(line,'\n')&&!feof(fp)){bad=1;break;}
    s=strchr(line,'#');if(s)*s=0;
    s=strtok(line," \t\r\n");
    while(s&&n<10){t[n++]=s;s=strtok(NULL," \t\r\n");}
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
    }else if(!strcmp(t[0],"CRPA.Target.Orbital")&&n==2){
      bad=crpa_parse_int(t[1],&v)||v<=0||in->ntarget==INT_MAX||
          (size_t)(in->ntarget+1)>SIZE_MAX/sizeof(int);
      if(bad)break;
      int *a=realloc(in->target,(size_t)(in->ntarget+1)*sizeof(*a));
      if(!a){bad=1;break;}
      in->target=a;a[in->ntarget++]=v;
    }else if(!strcmp(t[0],"CRPA.Target.Erange")&&n==3){
      bit=TARGET_WINDOW;in->target_window=1;
      bad=real_value(t[1],&in->target_emin)||real_value(t[2],&in->target_emax)||
          in->target_emin>=in->target_emax;
      if(!bad){in->target_emin/=HA_EV;in->target_emax/=HA_EV;
        bad=in->target_emin>=in->target_emax;}
    }else if(!strcmp(t[0],"CRPA.Symmetry")&&n==2){
      bit=SYM;
      if(!strcmp(t[1],"auto"))in->symmetry=CRPA_SYMMETRY_AUTO;
      else if(!strcmp(t[1],"covariant"))in->symmetry=CRPA_SYMMETRY_COVARIANT;
      else if(!strcmp(t[1],"time_reversal_only"))in->symmetry=CRPA_SYMMETRY_TR;
      else if(!strcmp(t[1],"none"))in->symmetry=CRPA_SYMMETRY_NONE;
      else bad=1;
    }else if(!strcmp(t[0],"CRPA.Numerical.TRProjection")&&n==2){
      bit=TRPROJ;
      if(!strcmp(t[1],"on"))in->numerical_tr=1;
      else if(strcmp(t[1],"off"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Auxiliary.Coefficients")&&n==2){
      bit=AUXC;
      if(!strcmp(t[1],"distributed"))in->distribute_aux_c=1;
      else if(strcmp(t[1],"replicated"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Output.Mode")&&n==2){
      bit=OUTMODE;
      if(!strcmp(t[1],"selected"))in->output_selected=1;
      else if(strcmp(t[1],"full"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Output.Preset")&&n==2){
      bit=OUTPRESET;
      if(!strcmp(t[1],"hubbard"))in->output_preset=OUTPUT_HUBBARD;
      else if(!strcmp(t[1],"onsite"))in->output_preset=OUTPUT_ONSITE;
      else if(!strcmp(t[1],"distance"))in->output_preset=OUTPUT_DISTANCE;
      else bad=1;
    }else if(!strcmp(t[0],"CRPA.Output.Distance.Ang")&&n==2){
      bit=OUTDIST;bad=real_value(t[1],&in->output_distance_ang)||in->output_distance_ang<=0;
    }else if(!strcmp(t[0],"CRPA.Output.Element")&&n==5){
      int element[4]={0};
      for(int l=0;l<4;l++){
        if(crpa_parse_int(t[l+1],element+l)||element[l]<=0)bad=1;
      }
      if(bad||in->noutput>=INT_MAX/4||
         (size_t)(in->noutput+1)>SIZE_MAX/sizeof(element)){bad=1;break;}
      int (*values)[4]=realloc(in->output,(size_t)(in->noutput+1)*sizeof(element));
      if(!values){bad=1;break;}
      in->output=values;memcpy(values[in->noutput++],element,sizeof(element));
    }else if(!strcmp(t[0],"CRPA.Guide.Term")&&n==10){
      CRPA_GuideTerm v={0};
      bad=crpa_parse_int(t[1],&v.guide)|crpa_parse_int(t[2],&v.atom)|
          crpa_parse_int(t[3],&v.ao)|crpa_parse_int(t[4],&v.spin);
      for(int l=0;l<3;l++)bad|=crpa_parse_int(t[5+l],v.R+l);
      bad|=real_value(t[8],&v.coefficient.r)|real_value(t[9],&v.coefficient.i);
      if(bad||v.guide<=0||v.atom<=0||v.ao<=0||v.spin<0||v.spin>1||
         in->nguide_terms>=INT_MAX/(int)sizeof(v)){bad=1;break;}
      CRPA_GuideTerm *g=realloc(in->guide_terms,(size_t)(in->nguide_terms+1)*sizeof(v));
      if(!g){bad=1;break;}
      in->guide_terms=g;g[in->nguide_terms++]=v;
    }else if(!strcmp(t[0],"CRPA.Guide.Center")&&n==6){
      CRPA_GuideCenter v={0};
      bad=crpa_parse_int(t[1],&v.guide)|crpa_parse_int(t[2],&v.site);
      for(int l=0;l<3;l++)bad|=real_value(t[3+l],v.center+l);
      if(bad||v.guide<=0||v.site<=0||in->nguide_centers>=INT_MAX/(int)sizeof(v)){bad=1;break;}
      for(int i=0;i<in->nguide_centers;i++)if(in->guide_centers[i].guide==v.guide)bad=1;
      if(bad)break;
      CRPA_GuideCenter *g=realloc(in->guide_centers,(size_t)(in->nguide_centers+1)*sizeof(v));
      if(!g){bad=1;break;}
      in->guide_centers=g;g[in->nguide_centers++]=v;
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
      else if(!strcmp(t[1],"isolated")){in->isolated=1;in->ewald.reciprocal=1;}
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
    }else if(!strcmp(t[0],"CRPA.Coulomb.OverlapCheck")&&n==2){
      bit=OVERLAP_CHECK;
      if(!strcmp(t[1],"on"))in->ewald.overlap_check=1;
      else if(strcmp(t[1],"off"))bad=1;
    }else if(!strcmp(t[0],"CRPA.Timing.Detailed")&&n==2){
      bit=TIMING_DETAIL;
      if(!strcmp(t[1],"on"))in->ewald.timing_detailed=1;
      else if(strcmp(t[1],"off"))bad=1;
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
    if((in->ewald.overlap_check||in->ewald.timing_detailed)&&
       (in->isolated||!in->ewald.reciprocal)){
      fprintf(stderr,"CRPA: overlap check and high-G timing require periodic reciprocal Coulomb\n");return 1;
    }
    if(in->target_window&&!in->mode){fprintf(stderr,"CRPA: target energy range requires cRPA mode\n");return 1;}
    if(in->ntarget){
      qsort(in->target,(size_t)in->ntarget,sizeof(int),target_order);
      for(int j=1;j<in->ntarget;j++)if(in->target[j]==in->target[j-1]){
        fprintf(stderr,"CRPA: duplicate target CWF index\n");return 1;
      }
    }
    if(in->output_selected){
      int invalid=(in->output_preset?(in->noutput!=0):(in->noutput<=0))||
        ((in->output_preset==OUTPUT_DISTANCE)!=!!(seen&OUTDIST));
      if(!invalid&&in->noutput){
        qsort(in->output,(size_t)in->noutput,sizeof(*in->output),output_order);
        for(int j=1;j<in->noutput;j++)
          if(!output_order(in->output[j-1],in->output[j]))invalid=1;
      }
      if(invalid){
        fprintf(stderr,"CRPA: use unique elements or one preset; distance requires a positive angstrom cutoff\n");
        return 1;
      }
    }else if(in->noutput||in->output_preset||(seen&OUTDIST)){
      fprintf(stderr,"CRPA: selection settings require CRPA.Output.Mode selected\n");
      return 1;
    }
    if(in->isolated){
      unsigned required=MODE|NB|CUT|METHOD|GCUT|GRID|FTGRID|LMAX|DK;
      bad=(seen&required)!=required||(in->mode==1&&!weighted)||
        (seen&(Q|SPLIT|EWALD|EPSCUT|CHOL))||in->nb<=0||in->nfreq<=0||
        in->ngroups!=1||in->distribute_aux_c||in->numerical_tr||
        (in->symmetry!=CRPA_SYMMETRY_AUTO&&in->symmetry!=CRPA_SYMMETRY_NONE)||
        in->ewald.reciprocal_cholesky||in->cutoff<0||
        in->solver_block<0||in->block<=0||in->frequency_tile<=0||
        in->ewald.cutoff_ry<=0||in->ewald.dk<=0||
        in->ewald.lmax<0||in->ewald.lmax>16||
        in->ewald.ft_nr<2||in->ewald.ft_nu<=in->ewald.lmax||
        in->ewald.ft_nphi<2*in->ewald.lmax+1||
        in->ewald.nrad<2||in->ewald.npolar<2||in->ewald.nazimuth<4||
        in->ewald.nazimuth%2!=0;
      if(!bad&&in->nR==0){
        in->R=calloc(1,sizeof(*in->R));
        if(!in->R)bad=1;else in->nR=1;
      }
      if(!bad&&(in->nR!=1||in->R[0][0]||in->R[0][1]||in->R[0][2]))bad=1;
      for(int it=0;!bad&&it<in->nguide_terms;it++){
        const CRPA_GuideTerm *g=in->guide_terms+it;
        if(g->R[0]||g->R[1]||g->R[2])bad=1;
      }
      in->symmetry=CRPA_SYMMETRY_NONE;
      if(bad)fprintf(stderr,"CRPA: isolated requires one group, R=0 for interactions and guide terms, isolated quadrature and Fourier grid; no periodic mesh\n");
      return bad;
    }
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
    if(in->numerical_tr&&((in->symmetry!=CRPA_SYMMETRY_NONE&&in->symmetry!=CRPA_SYMMETRY_TR)||
       in->distribute_aux_c||!in->ewald.reciprocal||in->ewald.reciprocal_cholesky)){
      fprintf(stderr,"CRPA: numerical TR projection requires none or time_reversal_only and replicated reciprocal direct\n");bad=1;
    }
    if(in->distribute_aux_c){
      int invalid=in->symmetry!=CRPA_SYMMETRY_COVARIANT||!in->ewald.reciprocal||
                  in->ewald.reciprocal_cholesky||in->solver_block<=0;
      for(int iw=0;iw<in->nfreq;iw++)
        if(in->frequency[iw].r!=0||in->frequency[iw].i!=0)invalid=1;
      if(invalid){
        fprintf(stderr,"CRPA: distributed auxiliary coefficients require static reciprocal direct and CRPA.Symmetry covariant\n");
        bad=1;
      }
    }
    if(in->output_selected&&(!in->ewald.reciprocal||
        in->ewald.reciprocal_cholesky||in->solver_block<=0)){
      fprintf(stderr,"CRPA: periodic selected output requires reciprocal direct and a distributed solver\n");
      bad=1;
    }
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
    if(in.noutput)in.output=malloc((size_t)in.noutput*sizeof(*in.output));
    if(in.nguide_terms)in.guide_terms=malloc((size_t)in.nguide_terms*sizeof(*in.guide_terms));
    if(in.ntarget)in.target=malloc((size_t)in.ntarget*sizeof(*in.target));
    if(in.nguide_centers)in.guide_centers=malloc((size_t)in.nguide_centers*sizeof(*in.guide_centers));
  }
  if(agreed(comm,(in.nfreq&&!in.frequency)||(in.nR&&!in.R)||
                 (in.noutput&&!in.output)||(in.nguide_terms&&!in.guide_terms)||
                 (in.nguide_centers&&!in.guide_centers)||(in.ntarget&&!in.target)))goto fail;
  if(in.nfreq&&MPI_Bcast(in.frequency,2*in.nfreq,MPI_DOUBLE,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.nR&&MPI_Bcast(in.R,3*in.nR,MPI_INT,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.noutput&&MPI_Bcast(in.output,4*in.noutput,MPI_INT,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.nguide_terms&&MPI_Bcast(in.guide_terms,(int)((size_t)in.nguide_terms*sizeof(*in.guide_terms)),MPI_BYTE,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.nguide_centers&&MPI_Bcast(in.guide_centers,(int)((size_t)in.nguide_centers*sizeof(*in.guide_centers)),MPI_BYTE,root,comm)!=MPI_SUCCESS)goto fail;
  if(in.ntarget&&MPI_Bcast(in.target,in.ntarget,MPI_INT,root,comm)!=MPI_SUCCESS)goto fail;
  *out=in;return 0;
fail:
  CRPA_RunInputFree(&in);return 1;
}

void CRPA_ProductionFree(CRPA_Production *run)
{
  if(run){CRPA_CaptureFree(&run->primary);CRPA_CaptureFree(&run->auxiliary);free(run->full_to_target);memset(run,0,sizeof(*run));}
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
      max_band>nao||nw<=0||nw>max_band||in->ngroups>nr||
      (in->numerical_tr&&max_band!=nao);
  if(!bad&&in->isolated){
    p.plan.nk=1;
    for(int l=0;l<3;l++)p.plan.kdims[l]=1;
  }else if(!bad)bad=CRPA_GammaPlanA(kdims,in->qdims,in->split,&p.plan);
  if(!bad&&!in->isolated)for(int l=0;l<3;l++){
    if(!isfinite(origin[l])){bad=1;break;}
    p.origin[0][l]=origin[l];
    /* Congruent origin on the fine grid, containing every primary k. */
    p.origin[1][l]=remainder(origin[l],1.0/p.plan.auxdims[l]);
  }
  if(agreed(comm,bad))return 1;
  p.nao=nao;p.nb=max_band;p.nw=p.nw_full=nw;p.numerical_tr=in->numerical_tr;
  bad=in->ntarget<0||in->ntarget>nw||(in->ntarget&&!in->target);
  for(int j=0;j<in->ntarget&&!bad;j++)
    if(in->target[j]<1||in->target[j]>nw||(j&&in->target[j]<=in->target[j-1]))bad=1;
  p.target_active=in->target_window||(in->ntarget&&in->ntarget!=nw);
  p.target_window=in->target_window;p.target_emin=in->target_emin;p.target_emax=in->target_emax;
  if(p.target_active&&(max_band!=nao||in->numerical_tr||in->distribute_aux_c||
      (in->symmetry!=CRPA_SYMMETRY_NONE&&in->symmetry!=CRPA_SYMMETRY_AUTO)))bad=1;
  if(agreed(comm,bad)){
    int rank;MPI_Comm_rank(comm,&rank);
    if(rank==0)fprintf(stderr,"CRPA: invalid target selection; subset/window requires complete KS basis, replicated coefficients, none/auto symmetry and no numerical TR projection\n");
    return 1;
  }
  if(in->ntarget&&in->ntarget!=nw){
    p.full_to_target=malloc((size_t)nw*sizeof(int));
    if(agreed(comm,!p.full_to_target)){free(p.full_to_target);return 1;}
    p.nw=in->ntarget;
    for(int j=0;j<nw;j++)p.full_to_target[j]=-1;
    for(int j=0;j<p.nw;j++)p.full_to_target[in->target[j]-1]=j;
  }
  *run=p;return 0;
}
int CRPA_ProductionPrepareSpinor(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run)
{
  if(agreed(comm,nao<=0||nao>INT_MAX/2))return 1;
  if(CRPA_ProductionPrepare(comm,in,kdims,origin,2*nao,min_band,max_band,nw,run))return 1;
  run->nao=nao;run->nspinor=2;
  return 0;
}
int CRPA_ProductionPrepareCollinear(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run)
{
  if(agreed(comm,min_band!=1||max_band<=0||max_band>INT_MAX/2||nw<=0||nw>INT_MAX/2))return 1;
  if(CRPA_ProductionPrepareSpinor(comm,in,kdims,origin,nao,1,2*max_band,2*nw,run))return 1;
  int bad=0;
  if(run->full_to_target)for(int j=0;j<run->nw_full;j+=2){
    int a=run->full_to_target[j],b=run->full_to_target[j+1];
    if((a<0)!=(b<0)||(a>=0&&(a%2||b!=a+1)))bad=1;
  }
  if(agreed(comm,bad)){
    int rank;MPI_Comm_rank(comm,&rank);
    if(rank==0)fprintf(stderr,"CRPA: collinear targets must select both spin columns of each selected spatial orbital\n");
    CRPA_ProductionFree(run);return 1;
  }
  run->collinear=1;return 0;
}
int CRPA_ProductionBegin(MPI_Comm comm,CRPA_Production *run,int stage)
{
  int bad=!run||stage<0||stage>1;
  if(!bad)bad=run->active!=-1||run->completed!=stage||run->nao<=0;
  if(agreed(comm,bad))return 1;
  CRPA_Capture *c=stage?&run->auxiliary:&run->primary;
  int nk=stage?run->plan.naux:run->plan.nk;
  bad=run->collinear?CRPA_CaptureAllocCollinearShared(comm,nk,run->nao,run->nb/2,run->nw/2,c):
      run->nspinor==2?
      CRPA_CaptureAllocSpinorShared(comm,nk,run->nao,run->nb,run->nw,c):
      CRPA_CaptureAllocShared(comm,nk,run->nao,run->nb,run->nw,c);
  if(agreed(comm,bad)){CRPA_CaptureFree(c);return 1;}
  c->nw_full=run->nw_full;c->full_to_target=run->full_to_target;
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
int CRPA_ProductionCollinearK(CRPA_Production *run,int spin,int leader,const double k[3],
     const double *E,int multiplicity,CRPA_LocalMatrix C,CRPA_LocalMatrix A,CRPA_LocalMatrix U)
{
  if(!run||!run->collinear||run->active<0||run->active>1)return 1;
  int stage=run->active;
  return CRPA_CaptureCollinearMeshK(stage?&run->auxiliary:&run->primary,
       stage?run->plan.auxdims:run->plan.kdims,run->origin[stage],spin,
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
  if(run->target_active){
    if(CRPA_CaptureTargetGauge(comm,c))return 1;
    if(run->target_window&&CRPA_CaptureTargetWindow(comm,c,run->target_emin,run->target_emax))return 1;
  }else if(run->nspinor&&run->plan.naux>0&&!run->numerical_tr&&CRPA_CaptureSpinorGauge(comm,c))return 1;
  run->completed++;run->active=-1;return 0;
}

static int output_size(const CRPA_RunInput *in,const CRPA_Production *run,size_t *n)
{
  if(!in||!run||in->nR<=0||in->nfreq<=0||run->nw<=0||run->nw>46340)return 1;
  CRPA_Options o={0};o.nw=run->nw;
  size_t count=in->output_selected?(size_t)in->noutput:CRPA_OutputCount(&o);
  if(!count||count>SIZE_MAX/(size_t)in->nR/(size_t)in->nfreq/sizeof(dcomplex))return 1;
  *n=count*(size_t)in->nR*in->nfreq;return 0;
}

static int zero_R(const int R[3])
{
  return !(R[0]||R[1]||R[2]);
}

static int preset_row(const CRPA_RunInput *in,const CRPA_CWFInfo *info,
                      const int R[3],int a,int b,int c,int d)
{
  switch(in->output_preset){
    case OUTPUT_HUBBARD:
      return (a==c&&b==d)||(zero_R(R)&&a==d&&b==c);
    case OUTPUT_ONSITE:
      return zero_R(R)&&info[a-1].atom==info[b-1].atom&&
             info[a-1].atom==info[c-1].atom&&info[a-1].atom==info[d-1].atom;
    case OUTPUT_DISTANCE: {
      if(a!=c||b!=d)return 0;
      double x[3];
      for(int l=0;l<3;l++){
        x[l]=info[b-1].center[l]-info[a-1].center[l];
        for(int j=0;j<3;j++)x[l]+=(double)R[j]*in->output_lattice[j][l];
      }
      double ang=BOHR_ANG*hypot(hypot(x[0],x[1]),x[2]);
      return ang<=in->output_distance_ang;
    }
    default: return 1;
  }
}

int CRPA_WriteInteractions(const char *path,const CRPA_RunInput *in,
     const CRPA_Production *run,const CRPA_CWFInfo *info,
     const dcomplex *bare,const dcomplex *screened,double capture_seconds,
     double calculation_seconds)
{
  size_t n;
  if(!path||!info||!bare||!screened||output_size(in,run,&n)||
     run->completed!=(in->isolated?1:2)||!run->primary.finished||
     (!in->isolated&&!run->auxiliary.finished)||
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
  fprintf(fp,"# OpenMX native cRPA Phase 2; %s complex U_abcd(R,z)\n",
          in->output_selected?"selected":"full");
  fprintf(fp,"# mode=%s subspace=%s gamma=%s nb=%d nw=%d nao=%d mu_Ha=%.17g kBT_Ha=%.17g\n",
      in->mode?"cRPA":"RPA",in->mode?"weighted":"none",in->isolated?"not_applicable":"midpoint_A",run->nb,run->nw,run->nao,
      run->primary.mu,run->primary.kbt);
  if(in->ntarget||in->target_window){
    fprintf(fp,"# CWF_construction_nw=%d target_nw=%d target_window=%s\n",run->nw_full,run->nw,run->target_window?"hard":"none");
    if(run->target_window)fprintf(fp,"# target_Erange_eV=%.17g %.17g reference_mu_Ha=%.17g\n",
      run->target_emin*HA_EV,run->target_emax*HA_EV,run->primary.mu);
    if(run->target_active)fprintf(fp,"# target_response_symmetry_effective=none\n");
    for(int j=0;j<run->nw_full;j++){
      int a=run->full_to_target?run->full_to_target[j]:j;
      if(a>=0)fprintf(fp,"# CWF_TARGET %d full_index=%d\n",a+1,j+1);
    }
  }
  fprintf(fp,"# spinor_components=%d spin_degeneracy=%d spin_mode=%s soc=%d\n",run->nspinor?2:1,run->nspinor?1:2,run->collinear?"CL":run->nspinor?"NC":"NM",run->soc);
  if(run->nspinor)fprintf(fp,"# spinor_tensor=non_antisymmetrized; diagonal self_direct is not a physical single-state Hubbard interaction\n");
  if(run->nspinor&&!in->isolated)fprintf(fp,"# spinor_symmetry_scope=finite_q_only gamma_quadrature=full little_group=off effective_symmetry_in_log=yes\n");
  if(in->numerical_tr)fprintf(fp,"# numerical_TR_projection=on TR_odd_operator_limit_Ha=1e-9 occupation=common_mu_primary_fixed_N original_CWF=unchanged details_in_log=yes\n");
  if(in->isolated){
    double electrons=0;
#ifdef CRPA_OPENMX
    for(int ga=1;ga<=atomnum;ga++)electrons+=Spe_Core_Charge[WhatSpecies[ga]];
    electrons-=system_charge;
#else
    for(int i=0;i<run->nb;i++)electrons+=(run->nspinor?1:2)*run->primary.state[0].f[i];
#endif
    int closed=CRPA_IsolatedClosedShell(run->primary.state,electrons);
    fprintf(fp,"# boundary=isolated occupation=%s response_kBT_Ha=%.17g nstate=1 charge_kernel=1/r\n",
            closed?"integer_closed_shell":"thermal_common_mu",closed?0.0:run->primary.kbt);
    fprintf(fp,"# static_ensemble=%s dynamic_ensemble=collisionless\n",
            in->mode?"fixed_N_residual":"fixed_N_full");
    fprintf(fp,"# R=0 is a finite-system sentinel, not a lattice cell\n");
#ifdef CRPA_OPENMX
    fprintf(fp,"# guide_type=%s molecular_charge=%.17g electron_count=%.17g\n",
       in->nguide_terms?"custom":CWF_Guiding_Orbital==1?"HO":CWF_Guiding_Orbital==2?"AO":"MO",
       system_charge,electrons);
#endif
  }
  else fprintf(fp,"# k=%d %d %d q=%d %d %d gamma_split=%d %d %d aux=%d %d %d\n",
      p->kdims[0],p->kdims[1],p->kdims[2],p->qdims[0],p->qdims[1],p->qdims[2],
      p->split[0],p->split[1],p->split[2],p->auxdims[0],p->auxdims[1],p->auxdims[2]);
  if(in->isolated)fprintf(fp,"# Coulomb isolated cutoff_Ry=%.17g K_grid=%d %d %d Lmax=%d Fourier_grid=%d %d %d DK=%.17g bohr^-1\n",
       e->cutoff_ry,e->nrad,e->npolar,e->nazimuth,e->lmax,e->ft_nr,e->ft_nu,e->ft_nphi,e->dk);
  else if(e->reciprocal)fprintf(fp,"# Coulomb reciprocal factor=%s cutoff_Ry=%.17g Lmax=%d grid=%d %d %d DK=%.17g bohr^-1\n",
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
      info[i].guide_center==4?"explicit_reference_center_bohr":info[i].guide_center==3?"undefined_reference_center":info[i].guide_center==2?"group_reference_center_bohr":info[i].guide_center?"guide_center_bohr":"center_bohr",
      info[i].center[0],info[i].center[1],info[i].center[2],info[i].label);
  if(in->output_selected)for(int i=0;i<run->nw;i++)
    fprintf(fp,"# CWF_SITE %d site_id=%d\n",i+1,info[i].guide_center==3?0:info[i].atom);
  if(in->output_preset){
    const char *name=in->output_preset==OUTPUT_HUBBARD?"hubbard":
                     in->output_preset==OUTPUT_ONSITE?"onsite":"distance";
    fprintf(fp,"# output_mode=selected preset=%s union_elements=%d\n",name,in->noutput);
    if(in->output_preset==OUTPUT_DISTANCE){
      int atoms=1;
      for(int i=0;i<run->nw;i++)if(info[i].guide_center!=1)atoms=0;
      fprintf(fp,"# distance_cutoff_ang=%.17g distance_centers=%s\n",
              in->output_distance_ang,atoms?"guide_atoms":"reference_centers");
    }
  }else if(in->output_selected)
    fprintf(fp,"# output_mode=selected elements_per_R_frequency=%d\n",in->noutput);
  fprintf(fp,"# R1 R2 R3 a b c d z_real_eV z_imag_eV bare_re_Ha bare_im_Ha screened_re_Ha screened_im_Ha bare_re_eV bare_im_eV screened_re_eV screened_im_eV kind\n");
  int nw=run->nw;size_t nf=(size_t)nw*nw;
  size_t count=in->output_selected?(size_t)in->noutput:nf*nf;
  for(int ir=0;ir<in->nR;ir++)for(int iw=0;iw<in->nfreq;iw++){
    const int *R=in->R[ir];int onsite=zero_R(R);
    size_t off=((size_t)ir*in->nfreq+iw)*count;
    for(size_t j=0;j<count;j++){
      int a,b,c,d;
      if(in->output_selected){
        const int *e=in->output[j];
        a=e[0];b=e[1];c=e[2];d=e[3];
      }else{
        c=(int)(j%nw)+1;a=(int)(j/nw%nw)+1;
        b=(int)(j/nf%nw)+1;d=(int)(j/nf/nw)+1;
      }
      if(!preset_row(in,info,R,a,b,c,d))continue;
      dcomplex v=bare[off+j],w=screened[off+j];
      const char *kind="tensor";
      if(a==c&&b==d)kind=onsite&&(!in->isolated||info[a-1].atom==info[b-1].atom)?
          (a==b?(run->nspinor?"self_direct":"U"):"Uprime"):"V";
      else if(onsite&&a==d&&b==c)kind="J";
      fprintf(fp,"%d %d %d %d %d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %s\n",
        R[0],R[1],R[2],a,b,c,d,in->frequency[iw].r*HA_EV,in->frequency[iw].i*HA_EV,
        v.r,v.i,w.r,w.i,v.r*HA_EV,v.i*HA_EV,w.r*HA_EV,w.i*HA_EV,kind);
    }
  }
  int bad=ferror(fp);
  if(!bad&&fprintf(fp,"# CRPA_COMPLETE\n")<0)bad=1;
  if(fclose(fp))bad=1;
  return bad;
}

#ifdef CRPA_OPENMX
static int int_order(const void *x,const void *y)
{
  int a=*(const int *)x,b=*(const int *)y;
  return (a>b)-(a<b);
}

static int push_output(CRPA_RunInput *in,int *capacity,int a,int b,int c,int d)
{
  const int limit=INT_MAX/4;
  if(in->noutput==limit)return 1;
  if(in->noutput==*capacity){
    int next=*capacity?(*capacity<=limit/2?2*(*capacity):limit):64;
    if((size_t)next>SIZE_MAX/sizeof(*in->output))return 1;
    int (*p)[4]=realloc(in->output,(size_t)next*sizeof(*p));
    if(!p)return 1;
    in->output=p;*capacity=next;
  }
  int *e=in->output[in->noutput++];
  e[0]=a;e[1]=b;e[2]=c;e[3]=d;
  return 0;
}

/* Expand only the union of requested orbital tuples over R, not a dense
   rank-four enumeration for Hubbard/distance. Preserve actual guide column order. */
static int expand_preset(CRPA_RunInput *in,int nw,const CRPA_CWFInfo *info)
{
  int cap=0,origin=0;
  if(!info||nw<=0||nw>46340||in->nR<=0||!in->R)return 1;
  for(int i=0;i<nw;i++){
    if(info[i].atom<=0||
       (in->output_preset==OUTPUT_DISTANCE&&info[i].guide_center!=1&&info[i].guide_center!=2&&info[i].guide_center!=4)||
       (in->output_preset==OUTPUT_ONSITE&&info[i].guide_center==3))return 1;
    for(int l=0;l<3;l++)if(!isfinite(info[i].center[l]))return 1;
  }
  for(int ir=0;ir<in->nR;ir++)origin|=zero_R(in->R[ir]);
  if(in->output_preset==OUTPUT_ONSITE){
    if(!origin)return 1;
    int *member=malloc((size_t)nw*sizeof(*member));
    unsigned char *used=calloc((size_t)nw,sizeof(*used));
    if(!member||!used){free(member);free(used);return 1;}
    for(int first=0;first<nw;first++)if(!used[first]){
      int n=0;
      for(int j=first;j<nw;j++)if(info[j].atom==info[first].atom){
        member[n++]=j+1;used[j]=1;
      }
      for(int a=0;a<n;a++)for(int b=0;b<n;b++)
        for(int c=0;c<n;c++)for(int d=0;d<n;d++)
          if(push_output(in,&cap,member[a],member[b],member[c],member[d])){
            free(member);free(used);return 1;
          }
    }
    free(member);free(used);
  }else{
    if(in->output_preset==OUTPUT_DISTANCE)
      for(int j=0;j<3;j++)for(int l=0;l<3;l++)if(!isfinite(in->output_lattice[j][l]))return 1;
    for(int a=1;a<=nw;a++)for(int b=1;b<=nw;b++){
      int keep=in->output_preset==OUTPUT_HUBBARD;
      for(int ir=0;!keep&&ir<in->nR;ir++)keep=preset_row(in,info,in->R[ir],a,b,a,b);
      if(keep&&push_output(in,&cap,a,b,a,b))return 1;
      if(in->output_preset==OUTPUT_HUBBARD&&origin&&a!=b&&push_output(in,&cap,a,b,b,a))return 1;
    }
  }
  if(!in->noutput)return 1;
  qsort(in->output,(size_t)in->noutput,sizeof(*in->output),output_order);
  return 0;
}

static int make_selection(const CRPA_RunInput *in,int nw,CRPA_OutputSelection *s,
                          int **pairs,int (**entry)[2])
{
  int n=in->noutput,unique=0;
  if(n<=0||n>INT_MAX/4||!in->output||nw<=0||nw>46340||
     (size_t)n>SIZE_MAX/sizeof(**entry)||(size_t)n>SIZE_MAX/2/sizeof(**pairs))return 1;
  *pairs=malloc(2*(size_t)n*sizeof(**pairs));
  *entry=malloc((size_t)n*sizeof(**entry));
  if(!*pairs||!*entry)return 1;
  for(int j=0;j<n;j++){
    const int *e=in->output[j];
    for(int k=0;k<4;k++)if(e[k]<=0||e[k]>nw)return 1;
    (*entry)[j][0]=(e[2]-1)+nw*(e[0]-1);
    (*entry)[j][1]=(e[1]-1)+nw*(e[3]-1);
    (*pairs)[2*j]=(*entry)[j][0];
    (*pairs)[2*j+1]=(*entry)[j][1];
  }
  qsort(*pairs,2*(size_t)n,sizeof(**pairs),int_order);
  for(int j=0;j<2*n;j++)
    if(!unique||(*pairs)[unique-1]!=(*pairs)[j])(*pairs)[unique++]=(*pairs)[j];
  for(int j=0;j<n;j++)for(int k=0;k<2;k++){
    int key=(*entry)[j][k];
    const int *match=bsearch(&key,*pairs,(size_t)unique,sizeof(**pairs),int_order);
    if(!match)return 1;
    (*entry)[j][k]=(int)(match-*pairs);
  }
  s->count=n;s->ncol=unique;s->pairs=*pairs;s->entry=(const int (*)[2])*entry;
  return 0;
}

int CRPA_OpenMXProductionRun(MPI_Comm comm,int root,const CRPA_RunInput *in,
     const CRPA_Production *run,const int *MP,const CRPA_CWFInfo *info,
     const char *path,double capture_seconds,const double lattice[3][3])
{
  int rank,nr,bad=0;size_t n=0;
  CRPA_RunInput expanded={0};
  dcomplex *bare=NULL,*screened=NULL;
  CRPA_Options o={0};
  CRPA_OutputSelection selection={0};
  int *pairs=NULL,(*entry)[2]=NULL;
  MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&nr);
  if(agreed(comm,!in||root<0||root>=nr))return 1;
  if(!in->enabled)return 0;
  bad=!run||run->completed!=(in->isolated?1:2)||!MP||(rank==root&&(!path||!info||!lattice));
  if(agreed(comm,bad))return 1;
  if(in->output_preset){
    expanded=*in;expanded.output=NULL;expanded.noutput=0;
    if(rank==root){
      memcpy(expanded.output_lattice,lattice,sizeof(expanded.output_lattice));
      bad=expand_preset(&expanded,run->nw,info);
      if(bad)fprintf(stderr,"CRPA: output preset has no valid elements or could not be expanded\n");
    }
    if(agreed(comm,bad))goto preset_fail;
    if(MPI_Bcast(&expanded.noutput,1,MPI_INT,root,comm)!=MPI_SUCCESS)goto preset_fail;
    if(rank!=root)expanded.output=malloc((size_t)expanded.noutput*sizeof(*expanded.output));
    if(agreed(comm,!expanded.output))goto preset_fail;
    if(MPI_Bcast(expanded.output,4*expanded.noutput,MPI_INT,root,comm)!=MPI_SUCCESS)goto preset_fail;
    in=&expanded;
  }
  bad=output_size(in,run,&n);
  if(!bad&&in->output_selected){
    bad=make_selection(in,run->nw,&selection,&pairs,&entry);
    if(bad&&rank==root)fprintf(stderr,"CRPA: selected CWF index out of range or unable to allocate the selection\n");
    o.output=&selection;
  }
  if(!bad&&rank==root){
    bare=malloc(n*sizeof(*bare));screened=malloc(n*sizeof(*screened));bad=!bare||!screened;
    if(in->output_selected&&!bad)
      printf("[cRPA] Selected output: %d elements, %d unique pair columns\n",selection.count,selection.ncol);
  }
  if(agreed(comm,bad)){free(bare);free(screened);free(pairs);free(entry);goto preset_fail;}
  o.root=root;o.nk=run->plan.nk;o.nw=run->nw;o.block=in->block;
  o.solver_block=in->solver_block;o.frequency_tile=in->frequency_tile;
  o.constrained=in->mode;o.kbt=run->primary.kbt;o.chol_trace_tol=in->chol_trace_tol;o.symmetry=run->target_active?CRPA_SYMMETRY_NONE:in->symmetry;
  double start=MPI_Wtime(),elapsed=0;
  if(in->isolated)
    bad=CRPA_OpenMXCapturedIsolated(comm,o,&run->primary,MP,&in->ewald,
        in->cutoff,in->nfreq,in->frequency,bare,screened);
  else bad=CRPA_OpenMXCapturedBZ(comm,o,&run->plan,&run->primary,&run->auxiliary,MP,
        in->nR,(const int (*)[3])in->R,in->ngroups,in->cache_bytes,&in->ewald,
        in->cutoff,in->nfreq,in->frequency,bare,screened);
  double local=MPI_Wtime()-start;
  if(MPI_Reduce(&local,&elapsed,1,MPI_DOUBLE,MPI_MAX,root,comm)!=MPI_SUCCESS)bad=1;
  if(!agreed(comm,bad)){
    if(rank==root)bad=CRPA_WriteInteractions(path,in,run,info,bare,screened,capture_seconds,elapsed);
  }else bad=1;
  free(bare);free(screened);free(pairs);free(entry);free(expanded.output);
  return agreed(comm,bad);
preset_fail:
  free(expanded.output);
  return 1;
}
#endif
