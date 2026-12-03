#include "CRPA_Native.h"
#include <math.h>
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>

static double dot(const double a[3],const double b[3])
{
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

static dcomplex phase(const double k[3],const int R[3])
{
  double x=2.0*acos(-1.0)*remainder(k[0]*R[0]+k[1]*R[1]+k[2]*R[2],1.0);
  dcomplex z={cos(x),sin(x)};
  return z;
}

static dcomplex product(dcomplex a,dcomplex b,dcomplex p)
{
  double r=a.r*b.r+a.i*b.i,i=a.r*b.i-a.i*b.r;
  dcomplex z={r*p.r-i*p.i,r*p.i+i*p.r};
  return z;
}

int CRPA_BuildPairs(int nao,const CRPA_AO *ao,const double a[3][3],
                    const double b[3][3],int *np,CRPA_Pair **pairs)
{
  int mu,nu,i,j,k,l,n=0,cap=0;
  double pi2=2.0*acos(-1.0);
  CRPA_Pair *p=NULL;
  if(nao<=0||!ao||!a||!b||!np||!pairs)return 1;
  *np=0;*pairs=NULL;
  for(i=0;i<3;i++)for(j=0;j<3;j++)
    if(!isfinite(dot(a[i],b[j]))||fabs(dot(a[i],b[j])-pi2*(i==j))>1e-8)return 1;
  for(mu=0;mu<nao;mu++){
    if(!isfinite(ao[mu].rc)||ao[mu].rc<=0)return 1;
    for(l=0;l<3;l++)if(!isfinite(ao[mu].tau[l]))return 1;
  }
  for(mu=0;mu<nao;mu++)for(nu=0;nu<nao;nu++){
    int lo[3],hi[3];
    double D[3],rc=ao[mu].rc+ao[nu].rc;
    for(l=0;l<3;l++)D[l]=ao[mu].tau[l]-ao[nu].tau[l];
    for(l=0;l<3;l++){
      double x=dot(D,b[l])/pi2,y=rc*sqrt(dot(b[l],b[l]))/pi2;
      double low=ceil(x-y-1e-10),high=floor(x+y+1e-10);
      if(!isfinite(low)||!isfinite(high)||low<INT_MIN+1.0||high>INT_MAX-1.0)goto fail;
      lo[l]=(int)low;hi[l]=(int)high;
    }
    for(i=lo[0];i<=hi[0];i++)for(j=lo[1];j<=hi[1];j++)for(k=lo[2];k<=hi[2];k++){
      CRPA_Pair t;
      double s[3],d;
      t.mu=mu;t.nu=nu;t.R[0]=i;t.R[1]=j;t.R[2]=k;
      for(l=0;l<3;l++){
        t.shift[l]=i*a[0][l]+j*a[1][l]+k*a[2][l];
        s[l]=ao[nu].tau[l]+t.shift[l]-ao[mu].tau[l];
      }
      d=sqrt(dot(s,s));
      if(d>rc+1e-10)continue;
      /* The smaller PAO support encloses the entire product. */
      t.radius=fmin(ao[mu].rc,ao[nu].rc);
      for(l=0;l<3;l++)t.center[l]=ao[mu].rc<=ao[nu].rc?ao[mu].tau[l]:ao[nu].tau[l]+t.shift[l];
      if(n==cap){
        int next=cap? (cap<=INT_MAX/2?2*cap:INT_MAX):256;
        CRPA_Pair *tmp;
        if(next<=cap||(size_t)next>SIZE_MAX/sizeof(*p))goto fail;
        tmp=realloc(p,(size_t)next*sizeof(*p));if(!tmp)goto fail;
        p=tmp;cap=next;
      }
      p[n++]=t;
    }
  }
  if(!n)goto fail;
  *np=n;*pairs=p;return 0;
fail:
  free(p);return 1;
}

int CRPA_Vertex(int np,const CRPA_Pair *pair,const CRPA_State *left,
                const CRPA_State *right,int first,int nt,dcomplex *M)
{
  int t,ip;
  dcomplex *ph;
  if(!pair||!left||!right||!M||!left->C||!right->C||np<=0||nt<=0||
     left->nao<=0||right->nao<=0||left->nb<=0||right->nb<=0||first<0||
     (long long)first+nt>INT_MAX||(long long)first+nt>(long long)left->nb*right->nb)return 1;
  if((size_t)np>SIZE_MAX/sizeof(*ph)||(size_t)np>SIZE_MAX/(size_t)nt/sizeof(*M))return 1;
  for(ip=0;ip<np;ip++)if(pair[ip].mu<0||pair[ip].mu>=left->nao||pair[ip].nu<0||pair[ip].nu>=right->nao)return 1;
  ph=malloc((size_t)np*sizeof(*ph));if(!ph)return 1;
  #pragma omp parallel for schedule(static)
  for(ip=0;ip<np;ip++)ph[ip]=phase(right->k,pair[ip].R);
  #pragma omp parallel for private(ip) schedule(static)
  for(t=0;t<nt;t++){
    int n=(first+t)/right->nb,m=(first+t)%right->nb;
    for(ip=0;ip<np;ip++){
      int mu=pair[ip].mu,nu=pair[ip].nu;
      M[ip+(size_t)t*np]=product(left->C[mu+(size_t)n*left->nao],
         right->C[nu+(size_t)m*right->nao],ph[ip]);
    }
  }
  free(ph);return 0;
}

int CRPA_FormFactor(int np,const CRPA_Pair *pair,const CRPA_State *left,
                    const CRPA_State *right,dcomplex *F)
{
  int ip,a,c;
  if(!pair||!left||!right||!F||!left->A||!right->A||
     left->nw<=0||left->nw!=right->nw||np<=0||left->nao<=0||right->nao<=0||
     (size_t)left->nw>SIZE_MAX/(size_t)left->nw/(size_t)np/sizeof(*F))return 1;
  for(ip=0;ip<np;ip++)if(pair[ip].mu<0||pair[ip].mu>=left->nao||pair[ip].nu<0||pair[ip].nu>=right->nao)return 1;
  #pragma omp parallel for private(a,c) schedule(static)
  for(ip=0;ip<np;ip++){
    dcomplex p=phase(right->k,pair[ip].R);
    for(c=0;c<right->nw;c++)for(a=0;a<left->nw;a++){
      dcomplex z=product(left->A[pair[ip].mu+(size_t)a*left->nao],
        right->A[pair[ip].nu+(size_t)c*right->nao],p);
      size_t ix=ip+(size_t)(a+(size_t)c*left->nw)*np;
      F[ix].r+=left->weight*z.r;
      F[ix].i+=left->weight*z.i;
    }
  }
  return 0;
}
