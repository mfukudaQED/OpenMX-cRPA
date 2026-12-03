#include "CRPA_Guide.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Adapted from Phase 1 omx_p1g3_ao_linear_guide.c:
 * coefficient normalization and modified Gram-Schmidt independence check.
 * The original AO-major storage is changed to OpenMX column-major storage.
 * Do not orthogonalize or otherwise modify the physical guide columns. */
int CRPA_GuideNormalize(size_t n,size_t nw,const double complex *in,
                        double complex *out)
{
  double complex *g=NULL,*orth=NULL;
  int ret=-1;
  if(!in||!out||!n||!nw||nw>n||n>SIZE_MAX/nw||
     n*nw>SIZE_MAX/sizeof(*g)) return -1;
  g=malloc(n*nw*sizeof(*g));
  orth=malloc(n*nw*sizeof(*orth));
  if(!g||!orth) goto done;
  for(size_t a=0;a<nw;a++){
    long double norm=0;
    for(size_t i=0;i<n;i++){
      double complex x=in[a*n+i];
      if(!isfinite(creal(x))||!isfinite(cimag(x))) goto done;
      norm=hypotl(norm,hypotl(creal(x),cimag(x)));
    }
    if(!isfinite(norm)||norm<=0) goto done;
    for(size_t i=0;i<n;i++){
      double complex x=in[a*n+i];
      g[a*n+i]=(double)(creal(x)/norm)+I*(double)(cimag(x)/norm);
      orth[a*n+i]=g[a*n+i];
    }
    for(size_t j=0;j<a;j++){
      double complex z=0;
      for(size_t i=0;i<n;i++) z+=conj(orth[j*n+i])*orth[a*n+i];
      for(size_t i=0;i<n;i++) orth[a*n+i]-=z*orth[j*n+i];
    }
    norm=0;
    for(size_t i=0;i<n;i++) norm=hypotl(norm,cabsl(orth[a*n+i]));
    /* Same 1e-20 squared-residual threshold as the Phase 1 API. */
    if(!isfinite(norm)||norm<=1e-10L) goto done;
    for(size_t i=0;i<n;i++) orth[a*n+i]/=(double)norm;
  }
  memcpy(out,g,n*nw*sizeof(*g));ret=0;
done:
  free(g);free(orth);return ret;
}

#ifdef CRPA_OPENMX
#include "CRPA_OpenMXDriver.h"
#include <stdio.h>
#include <strings.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include "Inputtools.h"

typedef struct {
  int nao,nw;
  double complex *g;
  char (*labels)[40];
} GuideSpecies;
static GuideSpecies *guides=NULL;
static int ns=0;

static void release(void)
{
  for(int s=0;s<ns;s++){free(guides[s].g);free(guides[s].labels);}
  free(guides);guides=NULL;ns=0;
}
int CRPA_GuideActive(void){return guides!=NULL;}

static int species_index(const char *name)
{
  for(int s=0;s<SpeciesNum;s++) if(!strcmp(name,SpeName[s])) return s;
  return -1;
}
static int ao_index(int s,int l,int radial,int component)
{
  int i=0;
  if(l<0||l>Spe_MaxL_Basis[s]||radial<0||
     radial>=Spe_Num_Basis[s][l]||component<0||component>=2*l+1) return -1;
  for(int a=0;a<l;a++) i+=(2*a+1)*Spe_Num_Basis[s][a];
  return i+(2*l+1)*radial+component;
}
static int parse_ao(int s,const char *token,int *l,int *radial)
{
  static const char *names[3][5]={{"s"},{"px","py","pz"},
      {"dz2","dx2-y2","dxy","dxz","dyz"}};
  const char *shells="spdf";
  const char *p=strchr(shells,token[0]);
  char *end;
  long r,m=-1;
  if(!p||!*token||!isdigit((unsigned char)token[1])) return -1;
  *l=(int)(p-shells);
  errno=0;r=strtol(token+1,&end,10);
  if(errno||r<1||r>INT_MAX) return -1;
  *radial=(int)r-1;
  if(*end==0 && *l==0) m=0;
  else if(*end==':' && end[1]){
    const char *a=end+1;
    if(*l<=2) for(int j=0;j<2*(*l)+1;j++)
      if(!strcmp(a,names[*l][j])) m=j;
    if(m<0&&isdigit((unsigned char)*a)){
      errno=0;m=strtol(a,&end,10);
      if(errno||*end||m<0||m>2*(*l)) return -1;
    }
  }
  if(m<0||m>2*(*l)) return -1;
  return ao_index(s,*l,*radial,(int)m);
}
static void fail(const char *message){CRPA_DriverAbort(message);}
static void add_column(int s,const char *label)
{
  GuideSpecies *g=&guides[s];
  if(!*label||strlen(label)>=sizeof(g->labels[0])||g->nw>=g->nao)
    fail("invalid guide label or too many guide columns");
  for(const char *p=label;*p;p++)
    if(!isalnum((unsigned char)*p)&&*p!='_'&&*p!='-'&&*p!='.')
      fail("guide names must contain only letters, digits, underscore, hyphen or dot");
  for(int j=0;j<g->nw;j++)
    if(!strcmp(label,g->labels[j])) fail("duplicate guide name");
  strcpy(g->labels[g->nw++],label);
}
static void set_term(int s,int l,int radial,int i,double w)
{
  GuideSpecies *g=&guides[s];
  if(i<0||!isfinite(w)||w==0||g->g[(size_t)(g->nw-1)*g->nao+i]!=0)
    fail("invalid or duplicate AO guide coefficient");
  g->g[(size_t)(g->nw-1)*g->nao+i]=w;
  CWF_Guiding_AO[s][l][radial]=1;
}
void CRPA_GuideRead(void)
{
  int t2g=0,r1=0,r2=-1,rank,total=0;
  double w1=1,w2=0;
  FILE *fp;
  release();
  input_logical("CWF.Guiding.T2G",&t2g,0);
  fp=input_find("<CWF.Guiding.Linear");
  if(!t2g&&!fp) return;
  if(t2g&&fp) fail("T2G and Linear guides are mutually exclusive");
  if(!CWF_Calc||CWF_Guiding_Orbital!=2||SpinP_switch!=0||SO_switch!=0||Cnt_switch!=0)
    fail("linear guides require CWF on, AO, nonmagnetic SOC-off uncontracted PAOs");
  if(!t2g){
    if(input_find("<CWF.Guiding.AOs")) fail("Linear and ordinary AO guides are mutually exclusive");
    fp=input_find("<CWF.Guiding.Linear");
    if(!fp) fail("missing Linear guide block");
  }
  guides=calloc((size_t)SpeciesNum,sizeof(*guides));
  if(!guides) fail("guide allocation failed");
  ns=SpeciesNum;
  for(int s=0;s<ns;s++){
    GuideSpecies *g=&guides[s];
    for(int l=0;l<=Spe_MaxL_Basis[s];l++){
      g->nao+=(2*l+1)*Spe_Num_Basis[s][l];
      for(int r=0;r<Spe_Num_Basis[s][l];r++) CWF_Guiding_AO[s][l][r]=0;
    }
    CWF_Num_predefined[s]=0;
    if(g->nao<=0||(size_t)g->nao>SIZE_MAX/(size_t)g->nao/sizeof(*g->g))
      fail("invalid AO dimensions");
    g->g=calloc((size_t)g->nao*g->nao,sizeof(*g->g));
    g->labels=calloc((size_t)g->nao,sizeof(*g->labels));
    if(!g->g||!g->labels) fail("guide allocation failed");
  }
  if(t2g){
    /* Preserve Phase 1's zero-based radial indices and disabled second shell. */
    int s=species_index("V");
    input_int("CWF.T2G.Radial.First",&r1,0);
    input_int("CWF.T2G.Radial.Second",&r2,-1);
    input_double("CWF.T2G.Weight.First",&w1,1.0);
    input_double("CWF.T2G.Weight.Second",&w2,0.0);
    if(s<0||r2< -1||r1==r2||!isfinite(w1)||!isfinite(w2)||
       (r2==-1&&w2!=0)||(!w1&&!w2)||ao_index(s,2,r1,2)<0||
       (r2>=0&&ao_index(s,2,r2,2)<0)) fail("invalid Phase 1 T2G settings");
    const char *names[]={"dxy","dxz","dyz"};
    for(int j=0;j<3;j++){
      add_column(s,names[j]);
      if(w1) set_term(s,2,r1,ao_index(s,2,r1,j+2),w1);
      if(r2>=0&&w2) set_term(s,2,r2,ao_index(s,2,r2,j+2),w2);
    }
  }else{
    char line[8192];int closed=0;
    while(fgets(line,sizeof(line),fp)){
      char *p,*name,*ao,*weight,*end,*hash;
      int s,terms=0,l,r,i;
      if(!strchr(line,'\n')&&!feof(fp)) fail("Linear guide line too long");
      hash=strchr(line,'#');if(hash)*hash=0;
      p=strtok(line," \t\r\n");if(!p)continue;
      if(!strcasecmp(p,"CWF.Guiding.Linear>")){
        if(strtok(NULL," \t\r\n")) fail("unexpected token after Linear block");
        closed=1;break;
      }
      s=species_index(p);name=strtok(NULL," \t\r\n");
      if(s<0||!name) fail("unknown species or missing Linear guide name");
      add_column(s,name);
      while((ao=strtok(NULL," \t\r\n"))){
        double w;
        weight=strtok(NULL," \t\r\n");
        if(!weight) fail("missing Linear guide weight");
        i=parse_ao(s,ao,&l,&r);
        errno=0;w=strtod(weight,&end);
        if(errno||end==weight||*end||i<0) fail("invalid Linear AO or weight");
        set_term(s,l,r,i,w);terms++;
      }
      if(!terms) fail("empty Linear guide");
    }
    if(!closed) fail("missing CWF.Guiding.Linear> terminator");
  }
  for(int s=0;s<ns;s++){
    GuideSpecies *g=&guides[s];
    if(g->nw&&CRPA_GuideNormalize(g->nao,g->nw,g->g,g->g))
      fail("zero or linearly dependent guide coefficients");
    CWF_Num_predefined[s]=g->nw;
  }
  for(int a=1;a<=atomnum;a++){
    int n=guides[WhatSpecies[a]].nw;
    if(total>INT_MAX-n)fail("too many CWFs");
    total+=n;
  }
  if(!total) fail("no selected guides on actual atoms");
  MPI_Comm_rank(mpi_comm_level1,&rank);
  if(rank==Host_ID) printf("CRPA: selected %d real linear AO guides\n",total);
  static int registered=0;
  if(!registered){if(atexit(release))fail("cannot register guide cleanup");registered=1;}
}
int CRPA_GuideFill(int s,int nao,int nw,double *out)
{
  if(!guides||s<0||s>=ns||nao!=guides[s].nao||nw!=guides[s].nw||
     (nw&&!out)) return -1;
  for(size_t i=0;i<(size_t)nao*nw;i++) out[i]=creal(guides[s].g[i]);
  return 0;
}
const char *CRPA_GuideLabel(int s,int j)
{
  if(!guides||s<0||s>=ns||j<0||j>=guides[s].nw)return NULL;
  return guides[s].labels[j];
}
#endif
