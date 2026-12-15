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
  if(!scf_convergence_flag||!CWF_Calc||
     (CRPA_OpenMXInput.isolated?(Solver!=2):
       (Solver!=3||way_of_kpoint!=3))||
     (SpinP_switch!=0&&SpinP_switch!=1&&SpinP_switch!=3)||(SpinP_switch!=3&&SO_switch!=0)||
     Cnt_switch!=0||MD_switch!=0||
     CWF_Guiding_Orbital<1||CWF_Guiding_Orbital>3||
     !isfinite(ChemP)||!isfinite(Beta)||Beta<=0)
    CRPA_DriverAbort("requires converged NOMD uncontracted PAOs; periodic Band with gamma-centered mesh or isolated NM/CL/NC Cluster");
  if(CRPA_OpenMXInput.isolated&&(xanes_calc||(SpinP_switch==3&&empty_occupation_flag)))
    CRPA_DriverAbort("isolated response requires ordinary common-mu Fermi occupations; XANES/forced empty states unsupported");
  if(CRPA_OpenMXInput.numerical_tr&&(SpinP_switch!=3||SO_switch!=1||CRPA_OpenMXInput.isolated||
       xanes_calc||empty_occupation_flag||GB_switch||Constraint_NCS_switch||
       Zeeman_NCS_switch||Zeeman_NCO_switch||E_Field_switch))
    CRPA_DriverAbort("numerical TR projection is an explicit nonmagnetic periodic NC/SOC option; fields, constraints and special occupations are excluded");
  if(CRPA_OpenMXInput.nguide_centers&&!CRPA_OpenMXInput.nguide_terms)
    CRPA_DriverAbort("CRPA.Guide.Center requires explicit CRPA.Guide.Term entries");
  if(CRPA_OpenMXInput.nguide_terms){
    if(SpinP_switch!=3)CRPA_DriverAbort("explicit complex guide terms currently require NC mode (SOC optional)");
    if(cwf2w90_output_flag||CWF_fileout_flag||CWF_Energy_Decomposition)
      CRPA_DriverAbort("custom guides: disable upstream CWF plotting/export and energy decomposition");
  }
  if(SpinP_switch==1){
    int nr;MPI_Comm_size(mpi_comm_level1,&nr);
    if(nr<2)CRPA_DriverAbort("CL cRPA requires at least two MPI ranks for separate spin worlds");
  }
  if(SpinP_switch==3&&GB_switch)CRPA_DriverAbort("generalized Bloch spin spirals are unsupported by the ordinary spinor capture");
  if(SpinP_switch!=0&&!CRPA_OpenMXInput.isolated){
    if(CRPA_OpenMXInput.distribute_aux_c)
      CRPA_DriverAbort("spinor q-star requires replicated auxiliary coefficients (S1a/b)");
  }else if(SpinP_switch!=0||CWF_Guiding_Orbital==3){
    if(CRPA_OpenMXInput.symmetry==CRPA_SYMMETRY_AUTO)
      CRPA_OpenMXInput.symmetry=CRPA_SYMMETRY_NONE;
    if(CRPA_OpenMXInput.symmetry!=CRPA_SYMMETRY_NONE||CRPA_OpenMXInput.distribute_aux_c)
      CRPA_DriverAbort("isolated or scalar MO modes require CRPA.Symmetry none and replicated auxiliary coefficients");
  }
  if(SpinP_switch==0&&CRPA_OpenMXInput.output_selected&&
     CRPA_OpenMXInput.symmetry!=CRPA_SYMMETRY_NONE&&CRPA_OpenMXInput.symmetry!=CRPA_SYMMETRY_COVARIANT&&
     !(CRPA_OpenMXInput.symmetry==CRPA_SYMMETRY_AUTO&&(CRPA_OpenMXInput.ntarget||CRPA_OpenMXInput.target_window)))
    CRPA_DriverAbort("scalar selected output requires CRPA.Symmetry none or covariant");
}
void CRPA_DriverOutput(CRPA_Production *run,const int *MP,double start)
{
  int rank,bad=0,all=0,idx=0,full_nw=run->nw_full?run->nw_full:run->nw;
  char path[2*YOUSO10+32];
  CRPA_CWFInfo *info=NULL;
  char (*labels)[80]=NULL;
  double elapsed=0,local=MPI_Wtime()-start,lattice[3][3];
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)lattice[i][j]=CRPA_OpenMXInput.isolated?0.0:tv[i+1][j+1];
  MPI_Comm_rank(mpi_comm_level1,&rank);
  run->soc=SO_switch;
  if(CRPA_OpenMXInput.numerical_tr){
    double electrons=0,local_spin=0,local_orb=0;
    for(int ga=1;ga<=atomnum;ga++)electrons+=Spe_Core_Charge[WhatSpecies[ga]];
    electrons-=system_charge;
    /* The converged Mulliken populations and orbital moments are available
       from the ordinary SCF. Test individual sites, not only their sum. */
    if(rank==Host_ID){
      if(!InitN_USpin||!InitN_DSpin||!Orbital_Moment_XYZ)bad=1;
      for(int ga=1;ga<=atomnum&&!bad;ga++){
        if(!Orbital_Moment_XYZ[ga]){bad=1;break;}
        double s=fabs(InitN_USpin[ga]-InitN_DSpin[ga]);
        double o=hypot(hypot(Orbital_Moment_XYZ[ga][0],Orbital_Moment_XYZ[ga][1]),Orbital_Moment_XYZ[ga][2]);
        if(!isfinite(s)||!isfinite(o)){bad=1;break;}
        local_spin=fmax(local_spin,s);local_orb=fmax(local_orb,o);
      }
      if(local_spin>1e-7||local_orb>1e-7)bad=1;
      printf("[cRPA] Numerical TR site moments: max spin=%.12e max orbital=%.12e muB; limit=1e-7\n",local_spin,local_orb);
    }
    if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
      CRPA_DriverAbort("numerical TR projection rejected: nonzero or unavailable local magnetic moments");
    double projection_start=MPI_Wtime();
    if(CRPA_ProjectPeriodicTR(mpi_comm_level1,Host_ID,&run->primary,&run->auxiliary,
         run->plan.kdims,run->plan.auxdims,run->origin[0],run->origin[1],electrons))
      CRPA_DriverAbort("numerical TR projection rejected: captured Hamiltonian or target does not close");
    double projection_local=MPI_Wtime()-projection_start,projection_max=0;
    if(MPI_Reduce(&projection_local,&projection_max,1,MPI_DOUBLE,MPI_MAX,Host_ID,mpi_comm_level1)!=MPI_SUCCESS)
      CRPA_DriverAbort("numerical TR timing reduction failed");
    if(rank==Host_ID)printf("[cRPA] Numerical TR projection elapsed_s=%.9g\n",projection_max);
    local=MPI_Wtime()-start;
  }
  if(rank==Host_ID){
    info=calloc((size_t)full_nw,sizeof(*info));
    labels=calloc((size_t)full_nw,sizeof(*labels));
    if(!info||!labels)bad=1;
    /* The guide atom position is a reference center, not a computed
       Wannier charge centroid. Preserve the actual CWF column ordering. */
    if(!bad&&CRPA_OpenMXInput.nguide_terms){
      for(int j=0;j<full_nw;j++){
        snprintf(labels[idx],sizeof(labels[idx]),"custom_guide_%d",j+1);
        info[idx].label=labels[idx];info[idx].guide_center=3;info[idx].atom=j+1;
        for(int i=0;i<CRPA_OpenMXInput.nguide_centers;i++){
          const CRPA_GuideCenter *c=CRPA_OpenMXInput.guide_centers+i;
          if(c->guide>full_nw){bad=1;break;}
          if(c->guide==j+1){
            info[idx].guide_center=4;info[idx].atom=c->site;
            memcpy(info[idx].center,c->center,sizeof(c->center));
          }
        }
        idx++;
      }
    }else if(!bad&&CWF_Guiding_Orbital==3){
      for(int g=0;g<Num_CWF_Grouped_Atoms&&!bad;g++){
        int count=CWF_Grouped_Atoms_EachNum[g];
        if(count<=0){bad=1;break;}
        double center[3]={0};
        for(int i=0;i<count;i++){
          int ga=CWF_Grouped_Atoms[g][i];
          if(ga<1||ga>atomnum){bad=1;break;}
          for(int l=0;l<3;l++)center[l]+=Gxyz[ga][l+1]/count;
        }
        for(int j=0;j<(run->collinear?2:1)*Num_CWF_MOs_Group[g]&&!bad;j++){
          if(idx>=full_nw){bad=1;break;}
          if(run->collinear)snprintf(labels[idx],sizeof(labels[idx]),"group_%d_mo_%d_s%d",g+1,j/2+1,j%2);
          else snprintf(labels[idx],sizeof(labels[idx]),"group_%d_mo_%d",g+1,j+1);
          info[idx].label=labels[idx];info[idx].guide_center=2;info[idx].atom=g+1;
          for(int l=0;l<3;l++)info[idx].center[l]=center[l];
          idx++;
        }
      }
    }else if(!bad)for(int ga=1;ga<=atomnum;ga++){
      int wan=WhatSpecies[ga];
      for(int j=0;j<(run->nspinor?2:1)*CWF_Num_predefined[wan];j++){
        if(idx>=full_nw){bad=1;break;}
        const char *name=run->nspinor?NULL:CRPA_GuideLabel(wan,j);
        if(run->collinear)snprintf(labels[idx],sizeof(labels[idx]),"atom_%d_guide_%d_s%d",ga,j/2+1,j%2);
        else if(name) snprintf(labels[idx],sizeof(labels[idx]),"atom_%d_%s",ga,name);
        else snprintf(labels[idx],sizeof(labels[idx]),"atom_%d_guide_%d",ga,j+1);
        info[idx].label=labels[idx];info[idx].guide_center=1;info[idx].atom=ga;
        for(int l=0;l<3;l++)info[idx].center[l]=Gxyz[ga][l+1];
        idx++;
      }
      if(bad)break;
    }
    if(idx!=full_nw)bad=1;
    if(!bad&&run->full_to_target){
      /* Compact metadata only; label storage retains the original order. */
      for(int j=0;j<full_nw;j++){
        int a=run->full_to_target[j];
        if(a>=0)info[a]=info[j];
      }
    }
    if(!bad&&run->target_active){
      printf("[cRPA] Target selection: %d of %d CWF columns; response symmetry none%s\n",
        run->nw,full_nw,CRPA_OpenMXInput.symmetry==CRPA_SYMMETRY_AUTO?" (auto fallback)":"");
      for(int j=0;j<full_nw;j++){
        int a=run->full_to_target?run->full_to_target[j]:j;
        if(a>=0)printf("[cRPA] Target %d <- CWF %d (%s)\n",a+1,j+1,info[a].label);
      }
    }
    int n=snprintf(path,sizeof(path),"%s%s.crpa.U",filepath,filename);
    if(n<0||(size_t)n>=sizeof(path))bad=1;
  }
  if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
    CRPA_DriverAbort("cannot construct CWF output metadata");
  if(MPI_Reduce(&local,&elapsed,1,MPI_DOUBLE,MPI_MAX,Host_ID,mpi_comm_level1)!=MPI_SUCCESS)
    CRPA_DriverAbort("capture timing reduction failed");
  CRPA_SetProjectedTRState(CRPA_OpenMXInput.numerical_tr?run->primary.state:NULL);
  int response_failed=CRPA_OpenMXProductionRun(mpi_comm_level1,Host_ID,&CRPA_OpenMXInput,
       run,MP,info,rank==Host_ID?path:NULL,elapsed,lattice);
  CRPA_SetProjectedTRState(NULL);
  if(response_failed)
    CRPA_DriverAbort(CRPA_OpenMXInput.isolated?"isolated cRPA or interaction output failed":"full BZ cRPA or interaction output failed");
  if(rank==Host_ID)printf("CRPA: completed interaction output %s\n",path);
  free(info);free(labels);
  CRPA_ProductionFree(run);
}
