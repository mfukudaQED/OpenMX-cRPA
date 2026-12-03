#include "CRPA_OpenMXDriver.h"
#include "CRPA_Guide.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* One ordinary NOMD calculation. All driver calls except K capture
   take place on the OpenMX parent communicator. */
CRPA_RunInput CRPA_OpenMXInput={0};

void CRPA_DriverAbort(const char *message)
{
  int rank;
  MPI_Comm_rank(mpi_comm_level1,&rank);
  if(rank==Host_ID){fprintf(stderr,"CRPA: %s\n",message);fflush(stderr);}
  MPI_Abort(mpi_comm_level1,1);
  exit(1);
}
void CRPA_DriverRead(int enabled,const char *path)
{
  CRPA_RunInputFree(&CRPA_OpenMXInput);
  if(!enabled)return;
  if(CRPA_RunInputRead(mpi_comm_level1,Host_ID,path,&CRPA_OpenMXInput)||
     !CRPA_OpenMXInput.enabled)
    CRPA_DriverAbort("CRPA.Calc on requires an enabled CRPA.Input file");
}
void CRPA_DriverCheck(void)
{
  if(!CRPA_OpenMXInput.enabled)return;
  if(!scf_convergence_flag||!CWF_Calc||Solver!=3||SpinP_switch!=0||
     SO_switch!=0||Cnt_switch!=0||MD_switch!=0||way_of_kpoint!=3||
     (CWF_Guiding_Orbital!=1&&CWF_Guiding_Orbital!=2)||
     !isfinite(ChemP)||!isfinite(Beta)||Beta<=0)
    CRPA_DriverAbort("requires converged NOMD band SCF, scalar uncontracted PAOs, gamma-centered mesh and real AO/HO guides");
}
void CRPA_DriverOutput(CRPA_Production *run,const int *MP,double start)
{
  int rank,bad=0,all=0,idx=0;
  char path[2*YOUSO10+32];
  CRPA_CWFInfo *info=NULL;
  char (*labels)[80]=NULL;
  double elapsed=0,local=MPI_Wtime()-start;
  MPI_Comm_rank(mpi_comm_level1,&rank);
  if(rank==Host_ID){
    info=calloc((size_t)run->nw,sizeof(*info));
    labels=calloc((size_t)run->nw,sizeof(*labels));
    if(!info||!labels)bad=1;
    /* The guide atom position is a reference center, not a computed
       Wannier charge centroid. Preserve the actual CWF column ordering. */
    if(!bad)for(int ga=1;ga<=atomnum;ga++){
      int wan=WhatSpecies[ga];
      for(int j=0;j<CWF_Num_predefined[wan];j++){
        if(idx>=run->nw){bad=1;break;}
        const char *name=CRPA_GuideLabel(wan,j);
        if(name) snprintf(labels[idx],sizeof(labels[idx]),"atom_%d_%s",ga,name);
        else snprintf(labels[idx],sizeof(labels[idx]),"atom_%d_guide_%d",ga,j+1);
        info[idx].label=labels[idx];info[idx].guide_center=1;
        for(int l=0;l<3;l++)info[idx].center[l]=Gxyz[ga][l+1];
        idx++;
      }
      if(bad)break;
    }
    if(idx!=run->nw)bad=1;
    int n=snprintf(path,sizeof(path),"%s%s.crpa.U",filepath,filename);
    if(n<0||(size_t)n>=sizeof(path))bad=1;
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
    CRPA_DriverAbort("cannot construct CWF output metadata");
  if(MPI_Reduce(&local,&elapsed,1,MPI_DOUBLE,MPI_MAX,Host_ID,mpi_comm_level1)!=MPI_SUCCESS)
    CRPA_DriverAbort("capture timing reduction failed");
  if(CRPA_OpenMXProductionRun(mpi_comm_level1,Host_ID,&CRPA_OpenMXInput,
       run,MP,info,rank==Host_ID?path:NULL,elapsed))
    CRPA_DriverAbort("full BZ cRPA or interaction output failed");
  if(rank==Host_ID)printf("CRPA: completed interaction output %s\n",path);
  free(info);free(labels);
  CRPA_ProductionFree(run);
}
