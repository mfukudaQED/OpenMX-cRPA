"""Prepare the private Phase 2 OpenMX derivative from an authorized source tree."""

from pathlib import Path
import shutil
import sys


def replace_once(text, old, new):
    """Replace exactly one known upstream anchor."""
    if text.count(old) != 1:
        raise ValueError("Expected a unique upstream anchor: " + old[:100])
    return text.replace(old, new, 1)


def patch_cwf(text):
    """Connect capture to the existing KS/polar loops without changing SCF."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_OpenMXDriver.h"\n')
    text = replace_once(text, 'double DM_func;\n', '''double DM_func;

/* Private cRPA state; never used by the ordinary CWF-only path. */
static CRPA_Production crpa_run;
static int crpa_aux=0;
''')
    text = replace_once(text, '  dcomplex *Full_EVec;\n',
                        '''  dcomplex *Full_EVec;
  double crpa_start=0.0;
  double *crpa_xyz=NULL,*crpa_eigen=NULL;
  double **crpa_eigen_rows=NULL;
  double **crpa_eigen_spins[2];
  int *crpa_weights=NULL;
''')
    anchor = '  My_NZeros = (int*)malloc(sizeof(int)*numprocs0);'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled) {
    const int dims[3]={knum_i,knum_j,knum_k};
    const double origin[3]={0.0,0.0,0.0};
    crpa_start=MPI_Wtime();
    int prep_error=SpinP_switch==1?
        CRPA_ProductionPrepareCollinear(mpi_comm_level1,&CRPA_OpenMXInput,dims,origin,
                               n,MinN,MaxN,TNum_CWFs,&crpa_run):
        CRPA_ProductionPrepare(mpi_comm_level1,&CRPA_OpenMXInput,dims,origin,
                               n,MinN,MaxN,TNum_CWFs,&crpa_run);
    if (prep_error ||
        CRPA_ProductionBegin(mpi_comm_level1,&crpa_run,0))
      CRPA_DriverAbort("main CWF mesh/window does not match CRPA settings");
  }

''' + anchor)
    text = replace_once(text, '    if (cwf2w90_output_flag){\n        char', '    if (!crpa_aux && cwf2w90_output_flag){\n        char') if '    if (cwf2w90_output_flag){\n        char' in text else text
    # Only the save block inside the k-loop is revisited by the auxiliary pass.
    text = replace_once(text, '      if (cwf2w90_output_flag){\n',
                        '      if (!crpa_aux && cwf2w90_output_flag){\n')
    text = replace_once(text, '  /* goto diagonalize1 if necessary. */',
                        '''  if (CRPA_OpenMXInput.enabled &&
      CRPA_ProductionFinish(mpi_comm_level1,&crpa_run,ChemP,Beta))
    CRPA_DriverAbort("CWF capture failed");

  /* goto diagonalize1 if necessary. */''')
    anchor = '  /*********************************************** \n                call FreeArrays_Col\n  ***********************************************/'
    text = replace_once(text, anchor, '''  /* Reuse the original k-worlds, distributed solver workspace and guides.
     Only the local k-loop metadata is replaced. The primary arrays and
     ordinary CWF output have already been completed. */
  if (CRPA_OpenMXInput.enabled && !crpa_aux) {
    int nwld=myworld2+1,worlds=0,bad=0,all=0,nt=0;
    int nk=crpa_run.plan.naux;
    const int *d=crpa_run.plan.auxdims;
    if ((size_t)nk>SIZE_MAX/3/sizeof(double) ||
        (size_t)nk>SIZE_MAX/(SpinP_switch+1)/sizeof(*crpa_eigen_rows)) bad=1;
    if (!bad) {
      crpa_xyz=malloc((size_t)3*nk*sizeof(double));
      crpa_weights=malloc((size_t)nk*sizeof(int));
      crpa_eigen_rows=malloc((size_t)(SpinP_switch+1)*nk*sizeof(*crpa_eigen_rows));
      crpa_eigen=calloc((size_t)(SpinP_switch+1)*((size_t)n+1),sizeof(double));
      bad=!crpa_xyz||!crpa_weights||!crpa_eigen_rows||!crpa_eigen;
    }
    if (MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
      CRPA_DriverAbort("auxiliary k metadata allocation failed");
    if (MPI_Allreduce(&nwld,&worlds,1,MPI_INT,MPI_MAX,MPI_CommWD1[myworld1])!=MPI_SUCCESS)
      CRPA_DriverAbort("auxiliary k-world count failed");
    knum_i=d[0];knum_j=d[1];knum_k=d[2];
    T_KGrids1=crpa_xyz;T_KGrids2=crpa_xyz+nk;T_KGrids3=crpa_xyz+2*(size_t)nk;
    T_k_op=crpa_weights;
    /* Gamma-centered time-reversal pairs. Use only one representative. */
    for (int ik=0;ik<nk;ik++) {
      int x=ik/d[2]/d[1],y=ik/d[2]%d[1],z=ik%d[2];
      int inv=((d[0]-x)%d[0]*d[1]+(d[1]-y)%d[1])*d[2]+(d[2]-z)%d[2];
      if (ik>inv) continue;
      T_KGrids1[nt]=(double)x/d[0];
      T_KGrids2[nt]=(double)y/d[1];
      T_KGrids3[nt]=(double)z/d[2];
      T_k_op[nt]=ik==inv?1:2;
      /* Eigenvalues are used only for the current owned k point. */
      for(int ss=0;ss<=SpinP_switch;ss++)
        crpa_eigen_rows[(size_t)ss*nk+nt]=crpa_eigen+(size_t)ss*(n+1);
      nt++;
    }
    if (worlds<1||nt<worlds) CRPA_DriverAbort("invalid auxiliary k-world layout");
    for(int ss=0;ss<=SpinP_switch;ss++)crpa_eigen_spins[ss]=crpa_eigen_rows+(size_t)ss*nk;
    EIGEN=crpa_eigen_spins;
    T_knum=nt;sum_weights=(double)nk;
    S_knum=(int)((long long)myworld2*nt/worlds);
    E_knum=(int)((long long)(myworld2+1)*nt/worlds)-1;
    num_kloop0=E_knum-S_knum+1;
    if (MPI_Allreduce(&num_kloop0,&max_num_kloop0,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS)
      CRPA_DriverAbort("auxiliary k-loop count failed");
    if (CRPA_ProductionBegin(mpi_comm_level1,&crpa_run,1))
      CRPA_DriverAbort("auxiliary capture allocation failed");
    crpa_aux=1;
    kloop=S_knum;
    Calc_CWF_Band_Col("allocate",0,spin,kloop,knum_i,knum_j,knum_k,
        T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
        myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
        is2,ie2,MP,n,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
        Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2,
        CntOLP,EIGEN,EVec1,Full_EVec,nkpath,n_perk,kpath,kname,S1,order_GA);
    goto diagonalize1;
  }
  if (crpa_aux) {
    crpa_aux=0;
    free(crpa_xyz);free(crpa_weights);free(crpa_eigen_rows);free(crpa_eigen);
    CRPA_DriverOutput(&crpa_run,MP,crpa_start);
  }

''' + anchor)
    # No auxiliary hopping allocation, population or output.
    text = replace_once(text, 'Allocate_Free_Band_Col_CWF( 1, myworld2, MPI_CommWD2, n, MaxN, TNum_CWFs, knum_i, knum_j, knum_k,',
                        'Allocate_Free_Band_Col_CWF( 1, myworld2, MPI_CommWD2, n, MaxN, TNum_CWFs, crpa_aux?1:knum_i, crpa_aux?1:knum_j, crpa_aux?1:knum_k,')
    text = replace_once(text, '  if (strcasecmp(mode,"free")==0){',
                        '''  if (strcasecmp(mode,"free")==0){
    if (crpa_aux) {
      Allocate_Free_Band_Col_CWF(2,myworld2,MPI_CommWD2,n,MaxN,TNum_CWFs,1,1,1,
                                &Cs,&Hs,&Vs,&Ws,&EVs_PAO,&WFs,&Hop);
      return 0.0;
    }
''')
    text = replace_once(text, '  if (own_calc_flag && cwf2w90_output_flag){',
                        '  if (own_calc_flag && !crpa_aux && cwf2w90_output_flag){')
    text = replace_once(text, '      DM_func += weight_kpoint*dif*dif/(double)numprocs2;',
                        '      if (!crpa_aux) DM_func += weight_kpoint*dif*dif/(double)numprocs2;')
    anchor = 'WFs[sp],   &ONE, &ONE, desc_CWF2 );'
    text = replace_once(text, anchor, anchor + '''

    if (CRPA_OpenMXInput.enabled) {
      CRPA_LocalMatrix cv={EVs_PAO,na_rows_CWF4,na_cols_CWF4,
          na_rows_CWF4?na_rows_CWF4:1,nblk_CWF4,nblk_CWF4,
          my_prow_CWF4,my_pcol_CWF4,np_rows_CWF4,np_cols_CWF4};
      CRPA_LocalMatrix av={WFs[sp],na_rows_CWF2,na_cols_CWF2,
          na_rows_CWF2?na_rows_CWF2:1,nblk_CWF2,nblk_CWF2,
          my_prow_CWF2,my_pcol_CWF2,np_rows_CWF2,np_cols_CWF2};
      CRPA_LocalMatrix uv={Hs,na_rows_CWF3,na_cols_CWF3,
          na_rows_CWF3?na_rows_CWF3:1,nblk_CWF3,nblk_CWF3,
          my_prow_CWF3,my_pcol_CWF3,np_rows_CWF3,np_cols_CWF3};
      double kv[3]={T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]};
      /* Capture failures are recorded by the existing capture object;
         all k-worlds must finish the collective schedule. */
      int capture_error=SpinP_switch==1?
        CRPA_ProductionCollinearK(&crpa_run,sp,myid2==0,kv,EIGEN[sp][kloop]+1,
                            (int)weight_kpoint,cv,av,uv):
        CRPA_ProductionK(&crpa_run,myid2==0,kv,EIGEN[sp][kloop]+1,
                            (int)weight_kpoint,cv,av,uv);
      if (capture_error) {
        (crpa_aux?&crpa_run.auxiliary:&crpa_run.primary)->failed=1;
      }
      if (crpa_aux) goto crpa_capture_done;
    }
''')
    text = replace_once(text, '  free(csum_orb);','crpa_capture_done:\n  free(csum_orb);')
    return text


def patch_nc_cwf(text):
    """Capture full-mesh NC spinors and reuse the native polar solver on the fine mesh."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_OpenMXDriver.h"\n#include <stdint.h>\n#include <float.h>\n')
    text = replace_once(text, 'double DM_func;\n', '''double DM_func;
static CRPA_Production crpa_nc_run;
static int crpa_nc_aux=0,crpa_nc_poly_min=1,crpa_nc_poly_max=0;
static int crpa_nc_custom(void)
{
  return CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.nguide_terms>0;
}
''')
    text = replace_once(text, '  dcomplex *Full_EVec;\n', '''  dcomplex *Full_EVec;
  double crpa_start=0.0;
  double *crpa_xyz=NULL,*crpa_eigen=NULL;
  double **crpa_rows=NULL,**crpa_spins[1];
  int *crpa_weights=NULL;
''')
    anchor='  My_NZeros = (int*)malloc(sizeof(int)*numprocs0);'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled) {
    const int dims[3]={knum_i,knum_j,knum_k};
    const double origin[3]={0,0,0};
    crpa_start=MPI_Wtime();
    crpa_nc_poly_min=MinN;crpa_nc_poly_max=MaxN;
    MinN=1;MaxN=n2;Num_KS_states_CWF=n2;
    if (CRPA_ProductionPrepareSpinor(mpi_comm_level1,&CRPA_OpenMXInput,
          dims,origin,n,MinN,MaxN,TNum_CWFs,&crpa_nc_run))
      CRPA_DriverAbort("NC cRPA requires the full spinor band count");
  }

''' + anchor)
    anchor='  Calc_CWF_Band_NonCol( "allocate", 0, kloop,knum_i,knum_j,knum_k,'
    text = replace_once(text,anchor,'''  if (CRPA_OpenMXInput.enabled) {
    if(CRPA_OpenMXInput.nguide_terms){
      for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
        const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
        if(g->atom>atomnum||g->guide>TNum_CWFs||
           g->ao>Spe_Total_CNO[WhatSpecies[g->atom]])
          CRPA_DriverAbort("custom guide atom, PAO or column out of range");
      }
      for(int j=1;j<=TNum_CWFs;j++){
        int has=0;
        for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
          const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
          if(g->guide==j&&(g->coefficient.r!=0||g->coefficient.i!=0))has=1;
        }
        if(!has)CRPA_DriverAbort("custom guide column has no nonzero term");
      }
    }
    if(T_knum!=crpa_nc_run.plan.nk)CRPA_DriverAbort("NC cRPA requires the full primary k mesh");
    for(int ik=0;ik<T_knum;ik++)
      if(T_k_op[ik]!=1)CRPA_DriverAbort("NC cRPA cannot use scalar time reversal");
    if(CRPA_ProductionBegin(mpi_comm_level1,&crpa_nc_run,0))
      CRPA_DriverAbort("NC primary allocation failed");
  }
''' + anchor)
    text = replace_once(text,'  for (kloop0=0; kloop0<max_num_kloop0; kloop0++){',
                        'crpa_nc_loop:\n  for (kloop0=0; kloop0<max_num_kloop0; kloop0++){')
    text = replace_once(text,'      if (cwf2w90_output_flag){\n\n        char fname_EVec',
                        '      if (!crpa_nc_aux && cwf2w90_output_flag){\n\n        char fname_EVec')
    text = replace_once(text,'  } /* kloop0 */','''  } /* kloop0 */

  if(CRPA_OpenMXInput.enabled &&
     CRPA_ProductionFinish(mpi_comm_level1,&crpa_nc_run,ChemP,Beta))
    CRPA_DriverAbort("NC CWF capture failed");
''')
    text = replace_once(text,'  for (kloop=0; kloop<T_knum; kloop++){\n    /* get ID in the zeroth world */',
                        '  if (!crpa_nc_aux) for (kloop=0; kloop<T_knum; kloop++){\n    /* get ID in the zeroth world */')
    anchor='  /****************************************************\n                       free arrays\n  ****************************************************/'
    text = replace_once(text,anchor,'''  if(CRPA_OpenMXInput.enabled&&!crpa_nc_aux){
    int nwld=myworld2+1,worlds=0,bad=0,all=0;
    int nk=crpa_nc_run.plan.naux;
    const int *d=crpa_nc_run.plan.auxdims;
    if((size_t)nk>SIZE_MAX/3/sizeof(double)||
       (size_t)nk>SIZE_MAX/sizeof(*crpa_rows))bad=1;
    if(!bad){
      crpa_xyz=malloc((size_t)3*nk*sizeof(double));
      crpa_rows=malloc((size_t)nk*sizeof(*crpa_rows));
      crpa_weights=malloc((size_t)nk*sizeof(int));
      crpa_eigen=calloc((size_t)n2+1,sizeof(double));
      bad=!crpa_xyz||!crpa_rows||!crpa_weights||!crpa_eigen;
    }
    if(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
      CRPA_DriverAbort("NC auxiliary metadata allocation failed");
    if(MPI_Allreduce(&nwld,&worlds,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||
       worlds<1||nk<worlds)CRPA_DriverAbort("NC auxiliary world layout failed");
    knum_i=d[0];knum_j=d[1];knum_k=d[2];
    T_KGrids1=crpa_xyz;T_KGrids2=crpa_xyz+nk;T_KGrids3=crpa_xyz+2*(size_t)nk;
    T_k_op=crpa_weights;
    for(int ik=0;ik<nk;ik++){
      T_KGrids1[ik]=(double)(ik/d[2]/d[1])/d[0];
      T_KGrids2[ik]=(double)(ik/d[2]%d[1])/d[1];
      T_KGrids3[ik]=(double)(ik%d[2])/d[2];
      T_k_op[ik]=1;crpa_rows[ik]=crpa_eigen;
    }
    crpa_spins[0]=crpa_rows;EIGEN=crpa_spins;
    T_knum=nk;sum_weights=(double)nk;
    S_knum=(int)((long long)myworld2*nk/worlds);
    E_knum=(int)((long long)(myworld2+1)*nk/worlds)-1;
    num_kloop0=E_knum-S_knum+1;
    if(MPI_Allreduce(&num_kloop0,&max_num_kloop0,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||
       CRPA_ProductionBegin(mpi_comm_level1,&crpa_nc_run,1))
      CRPA_DriverAbort("NC auxiliary capture allocation failed");
    crpa_nc_aux=1;kloop=S_knum;
    Calc_CWF_Band_NonCol("allocate",0,kloop,knum_i,knum_j,knum_k,
        T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
        myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
        is2,ie2,MP,n2,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
        Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2,
        CntOLP,EIGEN,EVec1,Full_EVec,nkpath,n_perk,kpath,kname,H1,order_GA);
    goto crpa_nc_loop;
  }
  if(crpa_nc_aux){
    crpa_nc_aux=0;
    free(crpa_xyz);free(crpa_rows);free(crpa_weights);free(crpa_eigen);
    CRPA_DriverOutput(&crpa_nc_run,MP,crpa_start);
  }

''' + anchor)
    text = replace_once(text,
        'Allocate_Free_Band_NonCol_CWF( 1, myworld2, MPI_CommWD2, n2, MaxN, TNum_CWFs, knum_i, knum_j, knum_k,',
        'Allocate_Free_Band_NonCol_CWF( 1, myworld2, MPI_CommWD2, n2, MaxN, TNum_CWFs, (crpa_nc_aux||crpa_nc_custom())?1:knum_i, (crpa_nc_aux||crpa_nc_custom())?1:knum_j, (crpa_nc_aux||crpa_nc_custom())?1:knum_k,')
    text = replace_once(text,'  if (strcasecmp(mode,"free")==0){','''  if (strcasecmp(mode,"free")==0){
    if(crpa_nc_aux||crpa_nc_custom()){
      Allocate_Free_Band_NonCol_CWF(2,myworld2,MPI_CommWD2,n2,MaxN,TNum_CWFs,1,1,1,
          &Cs,&Hs,&Vs,&Ws,&EVs_PAO,&WFs,&Hop);
      return 0.0;
    }
''')
    text = replace_once(text,'  if (own_calc_flag && cwf2w90_output_flag){',
                        '  if (own_calc_flag && !crpa_nc_aux && cwf2w90_output_flag){')
    text = replace_once(text,'        DM_func += weight_kpoint*dif*dif;',
                        '        if(!crpa_nc_aux&&!crpa_nc_custom())DM_func += weight_kpoint*dif*dif;')
    text = replace_once(text,'        weight = weight_CWF2(e,ChemP,in0,in1,out0,out1);',
                        '''        weight = weight_CWF2(e,ChemP,in0,in1,out0,out1);
        if(CRPA_OpenMXInput.enabled&&(m1<crpa_nc_poly_min||m1>crpa_nc_poly_max))weight=0.0;''')
    anchor='      /* AO and HO case: calculate <Bloch functions|guiding functions> */\n\n      if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){'
    text=replace_once(text,anchor,'''      /* Explicit cell-resolved spinor trial orbitals, in the existing C^H S projection. */
      if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.nguide_terms){
        for(m=0;m<=mmax-mmin;m++){
          for(i=0;i<TNum_CWFs;i++)InProd[(size_t)m*TNum_CWFs+i]=0;
          for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
            const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
            double th=-2.0*PI*(k1*g->R[0]+k2*g->R[1]+k3*g->R[2]);
            size_t row=MP[g->atom]-1+g->ao-1+(size_t)g->spin*(n2/2);
            double complex z=(g->coefficient.r+I*g->coefficient.i)*(cos(th)+I*sin(th));
            InProd[(size_t)m*TNum_CWFs+g->guide-1]+=InProd_BasisFunc[(size_t)m*n2+row]*z;
          }
        }
      }else if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){''')
    anchor='WFs,       &ONE, &ONE, desc_CWF2 );'
    text = replace_once(text,anchor,anchor+'''

    if(CRPA_OpenMXInput.enabled){
      CRPA_LocalMatrix cv={EVs_PAO,na_rows_CWF4,na_cols_CWF4,
        na_rows_CWF4?na_rows_CWF4:1,nblk_CWF4,nblk_CWF4,
        my_prow_CWF4,my_pcol_CWF4,np_rows_CWF4,np_cols_CWF4};
      CRPA_LocalMatrix av={WFs,na_rows_CWF2,na_cols_CWF2,
        na_rows_CWF2?na_rows_CWF2:1,nblk_CWF2,nblk_CWF2,
        my_prow_CWF2,my_pcol_CWF2,np_rows_CWF2,np_cols_CWF2};
      CRPA_LocalMatrix uv={Hs,na_rows_CWF3,na_cols_CWF3,
        na_rows_CWF3?na_rows_CWF3:1,nblk_CWF3,nblk_CWF3,
        my_prow_CWF3,my_pcol_CWF3,np_rows_CWF3,np_cols_CWF3};
      double kv[3]={T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]};
      if(CRPA_ProductionK(&crpa_nc_run,myid2==0,kv,EIGEN[0][kloop]+1,
                         (int)weight_kpoint,cv,av,uv))
        (crpa_nc_aux?&crpa_nc_run.auxiliary:&crpa_nc_run.primary)->failed=1;
      if(crpa_nc_aux||crpa_nc_custom())goto crpa_nc_capture_done;
    }
''')
    # Independent custom target dimension; leave upstream guide allocation
    # and ordinary CWF output untouched for the standard guide path.
    text = replace_once(text,'  for (spin=0; spin<1; spin++){\n    for (i=0; i<TNum_CWFs; i++){',
                        '  if(!crpa_nc_custom()) for (spin=0; spin<1; spin++){\n    for (i=0; i<TNum_CWFs; i++){')
    text = replace_once(text,'  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){\n    AllocateArrays_NonCol_QAO2();',
                        '  if (crpa_nc_custom()) { /* trial columns are supplied directly */ }\n  else if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){\n    AllocateArrays_NonCol_QAO2();')
    text = replace_once(text,'  n2 = n*2;','''  n2 = n*2;
  int crpa_nw=TNum_CWFs;
  if(crpa_nc_custom()){
    crpa_nw=0;
    for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++)
      if(CRPA_OpenMXInput.guide_terms[it].guide>crpa_nw)
        crpa_nw=CRPA_OpenMXInput.guide_terms[it].guide;
    if(crpa_nw<=0||crpa_nw>n2)CRPA_DriverAbort("invalid custom CWF dimension");
  }
  int TNum_CWFs=crpa_nw;
''')
    text = replace_once(text,'  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){\n    FreeArrays_NonCol_QAO2();',
                        '  if (!crpa_nc_custom() && (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2)){\n    FreeArrays_NonCol_QAO2();')
    text = replace_once(text,'  MP2 = (int*)malloc(sizeof(int)*(atomnum+1));\n\n  if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){',
                        '''  MP2 = (int*)malloc(sizeof(int)*(atomnum+1));
  if(CRPA_OpenMXInput.enabled&&!MP2)CRPA_DriverAbort("NC guide offsets allocation failed");

  if(crpa_nc_custom()) { /* keep the supplied TNum_CWFs */ }
  else if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){''')
    text = replace_once(text,'    if (myid2==0){\n      for (i=0; i<TNum_CWFs; i++){\n        dif = sv[i] - 1.0;',
                        '''    if(CRPA_OpenMXInput.enabled){
      if(info)CRPA_DriverAbort("NC CWF polar decomposition failed");
      if(crpa_nc_custom()&&myid2==0){
        double tol=DBL_EPSILON*MaxN*sv[0];
        if(!isfinite(sv[0])||sv[0]<=0||!isfinite(sv[TNum_CWFs-1])||
           sv[TNum_CWFs-1]<=tol)
          CRPA_DriverAbort("custom guide projection is rank deficient");
      }
    }
    if (myid2==0){
      for (i=0; i<TNum_CWFs; i++){
        dif = sv[i] - 1.0;''')
    return replace_once(text,'  free(csum1_orb);','crpa_nc_capture_done:\n  free(csum1_orb);')


def patch_input(text):
    """Enable the explicit sidecar in the regular OpenMX input."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_OpenMXDriver.h"\n')
    anchor='  input_logical("CWF.Calc",&CWF_Calc,0); /* default=off */'
    return replace_once(text,anchor,anchor+'''
  {
    int crpa_enabled=0;
    char crpa_path[YOUSO10];
    input_logical("CRPA.Calc",&crpa_enabled,0);
    if (crpa_enabled) {
      input_string("CRPA.Input",crpa_path,"crpa.in");
      CRPA_DriverRead(1,crpa_path);
    } else CRPA_DriverRead(0,NULL);
  }
''')


def patch_dft(text):
    """Check the supported converged NOMD state before CWF calculation."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_OpenMXDriver.h"\n')
    anchor='  if (CWF_Calc==1){\n\n    /* cluster and collinear calculation */'
    return replace_once(text,anchor,'  CRPA_DriverCheck();\n\n'+anchor)


MODULES = ("CRPA_Main CRPA_Gamma CRPA_Pair CRPA_Coulomb CRPA_Polarization "
           "CRPA_Screening CRPA_Distributed CRPA_DistributedQ CRPA_CWF "
           "CRPA_CWF_Capture CRPA_Production CRPA_OpenMX CRPA_OpenMXDriver").split()


def patch_make(text):
    """Use the project Intel MPI 2023 module ABI and append native objects."""
    lines=text.splitlines(keepends=True)
    for i,line in enumerate(lines):
        if line.startswith("MKLROOT ="):
            lines[i]="ifndef MKLROOT\n$(error Load the oneAPI MKL module before building)\nendif\n"
        elif line.startswith("CC ="):
            lines[i]="CC = mpiicc -O3 -march=core-avx2 -qopenmp -fcommon -I\${MKLROOT}/include -I\${MKLROOT}/include/fftw\n".replace("\\$","$")
        elif line.startswith("FC ="):
            lines[i]="FC = mpiifort -O3 -march=core-avx2 -qopenmp\n"
        elif line.startswith("LIB="):
            lines[i]="LIB = -L\${MKLROOT}/lib/intel64 -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -qmkl=sequential -lifcore -lpthread -lm -ldl\n".replace("\\$","$")
    text="".join(lines)
    anchor="openmx:\t$(OBJS)"
    extra="CRPA_OBJS = "+" ".join(x+".o" for x in MODULES)+"\n"
    extra+="OBJS += $(CRPA_OBJS)\n"
    extra+="CRPA_HEADERS = $(wildcard CRPA_*.h)\n"
    extra+="Input_std.o DFT.o Band_DFT_Col_CWF.o Band_DFT_NonCol_CWF.o: $(CRPA_HEADERS)\n"
    # The upstream explicit recipes use CC, not CPPFLAGS.
    extra+="Input_std.o DFT.o Band_DFT_Col_CWF.o Band_DFT_NonCol_CWF.o: CC += -DCRPA_OPENMX\n"
    # Explicit recipe, shared with the existing toolchain. Avoid importing
    # OpenMX's unguarded common globals into the independent numeric modules.
    for name in MODULES:
        flags="-DCRPA_SCALAPACK"
        if name=="CRPA_Coulomb":
            flags+=" -DCRPA_FT_OPENMX"
        if name in ("CRPA_OpenMX","CRPA_Production","CRPA_OpenMXDriver"):
            flags+=" -DCRPA_OPENMX"
        extra+=f"{name}.o: {name}.c $(CRPA_HEADERS) openmx_common.h\n\t$(CC) {flags} -std=c11 -I. -c $< -o $@\n"
    # Preserve original default target despite new explicit rules.
    return replace_once(text,anchor,".DEFAULT_GOAL := openmx\n"+extra+"\n"+anchor)



def patch_guide_input(text):
    """Read the linear guides before OpenMX computes CWF dimensions."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_Guide.h"\n')
    anchor = "  /* As a given set of orbitals, 'molecular orbitals' are used, which are calculated"
    text = replace_once(text, anchor, "  CRPA_GuideRead();\n\n" + anchor)
    anchor = "  /* set Energy_Decomposition_flag if CWF_Energy_Decomposition==1 */"
    return replace_once(text, anchor, '''  if (CRPA_GuideActive() && CWF_Energy_Decomposition)
    CRPA_DriverAbort("CWF energy decomposition is unsupported for linear guides");

''' + anchor)


def patch_guide_cluster(text):
    """Fill existing real QAO columns, leaving the legacy branch intact."""
    text = replace_once(text, '#include "openmx_common.h"\n',
                        '#include "openmx_common.h"\n#include "CRPA_Guide.h"\n')
    anchor = "        int mul,n0=0,n1=0; "
    return replace_once(text, anchor, anchor + '''
        if (CRPA_GuideActive()) {
          if (CRPA_GuideFill(wan1,tno1,NumLNOs,QAO_coes[spin][Gc_AN])) {
            fprintf(stderr,"ERROR: invalid linear QAO dimensions\\n");
            MPI_Abort(mpi_comm_level1,1);
          }
        }
        else''')


def patch_cluster_c1(text):
    """Capture the ordinary closed-shell Cluster polar factor before freeing its matrices."""
    text = replace_once(text, '#include "CRPA_Guide.h"\n',
                        '#include "CRPA_Guide.h"\n#include "CRPA_OpenMXDriver.h"\n#include <float.h>\n#include <stdint.h>\n')
    # The real upstream matrices are block-cyclic; convert local entries only.
    anchor = 'double Cluster_DFT_Col_CWF(\n'
    text = replace_once(text, anchor, '''/* C1 captures the actual molecular CWF once, then releases upstream scratch. */
static CRPA_Production crpa_cluster_run;
static double crpa_cluster_start;
/* Local real matrices use the same block-cyclic layout as the capture API. */
static dcomplex *crpa_cluster_real(const double *src,int rows,int cols)
{
  if(rows<0||cols<0||(rows&&cols&&!src)||
     (rows&&(size_t)cols>SIZE_MAX/(size_t)rows/sizeof(dcomplex)))return NULL;
  size_t n=(size_t)rows*cols;
  dcomplex *out=malloc((n?n:1)*sizeof(*out));
  if(out)for(size_t i=0;i<n;i++)out[i]=(dcomplex){src[i],0.0};
  return out;
}

''' + anchor)
    # Full KS bands are required for the residual polarization. For Poly
    # retain its actual energy window in the projection, not the band count.
    anchor = '  if (CWF_WindowF_switch==0){ // Poly\n\n    /* find MaxN */'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled && CRPA_OpenMXInput.isolated) {
    if (CRPA_OpenMXInput.nb!=(SpinP_switch==1?2*n:n))
      CRPA_DriverAbort("isolated cRPA requires every molecular KS band");
    TNum_PAOs=n; MinN=1; MaxN=n; Num_KS_states_CWF=n;
  }
  else if (CWF_WindowF_switch==0){ // Poly

    /* find MaxN */''')
    anchor = '      weight = weight_CWF2(e,ChemP,in0,in1,out0,out1); '
    text = replace_once(text, anchor, anchor + '''
      if (CRPA_OpenMXInput.enabled && CRPA_OpenMXInput.isolated &&
          !(out0<e-ChemP && e-ChemP<out1)) weight=0.0;''')
    anchor = '  /*\n  for (i=0; i<TNum_CWFs; i++){\n    printf("ZZZ1 of Cs'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled && CRPA_OpenMXInput.isolated) {
    if (info || TNum_CWFs<=0 || !isfinite(sv[0]) || sv[0]<=0.0 ||
        !isfinite(sv[TNum_CWFs-1]) || sv[TNum_CWFs-1]<=DBL_EPSILON*MaxN*sv[0])
      CRPA_DriverAbort("C1 molecular guiding projection is rank deficient or SVD failed");
  }

''' + anchor)
    anchor = 'WFs[sp],   &ONE, &ONE, desc_CWF2 );'
    text = replace_once(text, anchor, anchor + '''

  if (CRPA_OpenMXInput.enabled && CRPA_OpenMXInput.isolated) {
    const int dims[3]={1,1,1};
    const double origin[3]={0.0,0.0,0.0};
    crpa_cluster_start=MPI_Wtime();
    int rc=SpinP_switch==1?
      CRPA_ProductionPrepareCollinear(mpi_comm_level1,&CRPA_OpenMXInput,
         dims,origin,n,MinN,MaxN,TNum_CWFs,&crpa_cluster_run):
      CRPA_ProductionPrepare(mpi_comm_level1,&CRPA_OpenMXInput,
         dims,origin,n,MinN,MaxN,TNum_CWFs,&crpa_cluster_run);
    if (rc||CRPA_ProductionBegin(mpi_comm_level1,&crpa_cluster_run,0))
      CRPA_DriverAbort("isolated molecular capture allocation failed");
    dcomplex *c=crpa_cluster_real(EVs_PAO,na_rows_CWF4,na_cols_CWF4);
    dcomplex *a=crpa_cluster_real(WFs[sp],na_rows_CWF2,na_cols_CWF2);
    dcomplex *u=crpa_cluster_real(Hs,na_rows_CWF3,na_cols_CWF3);
    if (!c||!a||!u) CRPA_DriverAbort("C1 local real matrix conversion failed");
    CRPA_LocalMatrix cv={c,na_rows_CWF4,na_cols_CWF4,
         na_rows_CWF4?na_rows_CWF4:1,nblk_CWF4,nblk_CWF4,
         my_prow_CWF4,my_pcol_CWF4,np_rows_CWF4,np_cols_CWF4};
    CRPA_LocalMatrix av={a,na_rows_CWF2,na_cols_CWF2,
         na_rows_CWF2?na_rows_CWF2:1,nblk_CWF2,nblk_CWF2,
         my_prow_CWF2,my_pcol_CWF2,np_rows_CWF2,np_cols_CWF2};
    CRPA_LocalMatrix uv={u,na_rows_CWF3,na_cols_CWF3,
         na_rows_CWF3?na_rows_CWF3:1,nblk_CWF3,nblk_CWF3,
         my_prow_CWF3,my_pcol_CWF3,np_rows_CWF3,np_cols_CWF3};
    rc=SpinP_switch==1?
      CRPA_ProductionCollinearK(&crpa_cluster_run,sp,myid1==0,origin,ko[sp]+1,1,cv,av,uv):
      CRPA_ProductionK(&crpa_cluster_run,myid1==0,origin,ko[sp]+1,1,cv,av,uv);
    if (rc)crpa_cluster_run.primary.failed=1;
    free(c);free(a);free(u);
    if (CRPA_ProductionFinish(mpi_comm_level1,&crpa_cluster_run,ChemP,Beta))
      CRPA_DriverAbort("C1 molecular capture aggregation failed");
  }
''')
    # The original CWF routine finishes its own output and frees its arrays
    # before the isolated response consumes the captured state.
    anchor = '  /* for elapsed time */\n\n  MPI_Barrier(mpi_comm_level1);\n  dtime(&TEtime);'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled && CRPA_OpenMXInput.isolated)
    CRPA_DriverOutput(&crpa_cluster_run,MP,crpa_cluster_start);

''' + anchor)
    return text


def patch_cluster_nc(text):
    """Connect isolated NC/SOC polar matrices and explicit finite-system guides."""
    text=replace_once(text,'#include "openmx_common.h"\n',
                      '#include "openmx_common.h"\n#include "CRPA_OpenMXDriver.h"\n#include <float.h>\n#include <stdint.h>\n')
    anchor='double DM_func;\n'
    text=replace_once(text,anchor,anchor+'''static CRPA_Production crpa_cluster_nc_run;
static double crpa_cluster_nc_start;
static int crpa_cluster_nc_custom(void)
{
  return CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated&&CRPA_OpenMXInput.nguide_terms>0;
}
''')
    anchor='  if (CWF_WindowF_switch==0){ // Poly\n\n    /* find MaxN */'
    text=replace_once(text,anchor,'''  if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated){
    if(CRPA_OpenMXInput.nb!=n2)CRPA_DriverAbort("isolated NC requires all spinor KS bands");
    TNum_PAOs=n;TNum_PAOs2=n2;MinN=1;MaxN=n2;Num_KS_states_CWF=n2;
  }
  else if (CWF_WindowF_switch==0){ // Poly

    /* find MaxN */''')
    anchor='  /* setting of arrays for SCALAPCK */\n\n  Allocate_Free_Cluster_NonCol_CWF( 1,'
    text=replace_once(text,anchor,'''  if(crpa_cluster_nc_custom()){
    TNum_CWFs=0;
    for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
      const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
      if(g->atom<1||g->atom>atomnum||g->ao<1||
         g->ao>Spe_Total_CNO[WhatSpecies[g->atom]]||g->spin<0||g->spin>1||
         g->R[0]||g->R[1]||g->R[2]||g->guide<1||g->guide>n2)
        CRPA_DriverAbort("invalid isolated custom spinor guide");
      if(g->guide>TNum_CWFs)TNum_CWFs=g->guide;
    }
    for(int j=1;j<=TNum_CWFs;j++){
      int has=0;
      for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
        const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
        if(g->guide==j&&(g->coefficient.r!=0||g->coefficient.i!=0))has=1;
      }
      if(!has)CRPA_DriverAbort("empty isolated custom guide column");
    }
  }
  if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated){
    const int dims[3]={1,1,1};
    const double origin[3]={0,0,0};
    crpa_cluster_nc_start=MPI_Wtime();
    if(CRPA_ProductionPrepareSpinor(mpi_comm_level1,&CRPA_OpenMXInput,
          dims,origin,n2/2,MinN,MaxN,TNum_CWFs,&crpa_cluster_nc_run)||
       CRPA_ProductionBegin(mpi_comm_level1,&crpa_cluster_nc_run,0))
      CRPA_DriverAbort("isolated NC capture allocation failed");
  }

''' + anchor)
    anchor='      /* AO and HO case: calculate <Bloch functions|guiding functions> */\n\n      if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){'
    text=replace_once(text,anchor,'''      /* InProd_BasisFunc is already globally reduced: do not reduce
         the explicit spinor projection a second time. */
      if(crpa_cluster_nc_custom()){
        for(m=0;m<=mmax-mmin;m++){
          for(i=0;i<TNum_CWFs;i++)InProd[(size_t)m*TNum_CWFs+i]=0;
          for(int it=0;it<CRPA_OpenMXInput.nguide_terms;it++){
            const CRPA_GuideTerm *g=CRPA_OpenMXInput.guide_terms+it;
            size_t row=MP[g->atom]-1+g->ao-1+(size_t)g->spin*(n2/2);
            InProd[(size_t)m*TNum_CWFs+g->guide-1]+=
                InProd_BasisFunc[(size_t)m*n2+row]*(g->coefficient.r+I*g->coefficient.i);
          }
        }
      }else if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){''')
    anchor='      /* MPI_Allreduce of InProd */       \n\n      if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){'
    text=replace_once(text,anchor,anchor.replace('if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2)',
          'if (!crpa_cluster_nc_custom() && (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2))'))
    anchor='      weight = weight_CWF2(e,ChemP,in0,in1,out0,out1); '
    text=replace_once(text,anchor,anchor+'''
      if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated&&
         !(out0<e-ChemP&&e-ChemP<out1))weight=0.0;''')
    anchor='  /*\n  if (myid==0){\n    for (i=0; i<TNum_CWFs; i++){\n      printf("ZZZ1 of Cs'
    text=replace_once(text,anchor,'''  if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated&&
     (info||TNum_CWFs<=0||!isfinite(sv[0])||sv[0]<=0||
      !isfinite(sv[TNum_CWFs-1])||sv[TNum_CWFs-1]<=DBL_EPSILON*MaxN*sv[0]))
    CRPA_DriverAbort("isolated NC molecular guiding projection failed or is rank deficient");

'''+anchor)
    anchor='WFs,       &ONE, &ONE, desc_CWF2 );'
    text=replace_once(text,anchor,anchor+'''

  if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated){
    const double origin[3]={0,0,0};
    CRPA_LocalMatrix cv={EVs_PAO,na_rows_CWF4,na_cols_CWF4,
      na_rows_CWF4?na_rows_CWF4:1,nblk_CWF4,nblk_CWF4,
      my_prow_CWF4,my_pcol_CWF4,np_rows_CWF4,np_cols_CWF4};
    CRPA_LocalMatrix av={WFs,na_rows_CWF2,na_cols_CWF2,
      na_rows_CWF2?na_rows_CWF2:1,nblk_CWF2,nblk_CWF2,
      my_prow_CWF2,my_pcol_CWF2,np_rows_CWF2,np_cols_CWF2};
    CRPA_LocalMatrix uv={Hs,na_rows_CWF3,na_cols_CWF3,
      na_rows_CWF3?na_rows_CWF3:1,nblk_CWF3,nblk_CWF3,
      my_prow_CWF3,my_pcol_CWF3,np_rows_CWF3,np_cols_CWF3};
    if(CRPA_ProductionK(&crpa_cluster_nc_run,myid==0,origin,ko+1,1,cv,av,uv))
      crpa_cluster_nc_run.primary.failed=1;
    if(CRPA_ProductionFinish(mpi_comm_level1,&crpa_cluster_nc_run,ChemP,Beta))
      CRPA_DriverAbort("isolated NC capture aggregation failed");
    /* Custom column count need not match upstream CWF metadata. */
    if(crpa_cluster_nc_custom())goto crpa_cluster_nc_free;
  }
''')
    anchor='  free(Hop);\n  free(TmpEVec1);'
    text=replace_once(text,anchor,'crpa_cluster_nc_free:\n'+anchor)
    anchor='  /* for elapsed time */\n\n  MPI_Barrier(mpi_comm_level1);\n  dtime(&TEtime);'
    text=replace_once(text,anchor,'''  if(CRPA_OpenMXInput.enabled&&CRPA_OpenMXInput.isolated)
    CRPA_DriverOutput(&crpa_cluster_nc_run,MP,crpa_cluster_nc_start);

'''+anchor)
    return text


def patch_guide_make(text):
    """Add only the guide object and its consumer dependency."""
    text = replace_once(text, "OBJS += $(CRPA_OBJS)\n",
                        "OBJS += $(CRPA_OBJS) CRPA_Guide.o\n")
    anchor = "openmx:\t$(OBJS)"
    # Keep the default OpenMX target and the existing build ABI.
    return replace_once(text, anchor, """Cluster_DFT_Col_CWF.o: $(CRPA_HEADERS)
Cluster_DFT_Col_CWF.o: CC += -DCRPA_OPENMX
Cluster_DFT_NonCol_CWF.o: $(CRPA_HEADERS)
Cluster_DFT_NonCol_CWF.o: CC += -DCRPA_OPENMX
CRPA_Guide.o: CRPA_Guide.c $(CRPA_HEADERS) openmx_common.h
\t$(CC) -DCRPA_OPENMX -std=c11 -I. -c $< -o $@

""" + anchor)

def patch_full_poly(text):
    """Retain the original Poly projection interval and capture all KS bands."""
    text = replace_once(text, 'static int crpa_aux=0;\n',
                        'static int crpa_aux=0;\nstatic int crpa_poly_min=0,crpa_poly_max=0;\n')
    text = replace_once(text, '  if (CRPA_OpenMXInput.enabled) {\n    const int dims',
                        '''  if (CRPA_OpenMXInput.enabled && CWF_WindowF_switch==0) {
    crpa_poly_min=MinN;crpa_poly_max=MaxN;
    MinN=1;MaxN=n;Num_KS_states_CWF=n;
  }
  if (CRPA_OpenMXInput.enabled) {
    const int dims''')
    return replace_once(text, 'weight = weight_CWF2(e,ChemP,in0,in1,out0,out1);',
                        '''weight = weight_CWF2(e,ChemP,in0,in1,out0,out1);
        if (CRPA_OpenMXInput.enabled && (m1<crpa_poly_min || m1>crpa_poly_max))
          weight=0.0;''')


def patch_fast_cwf(text):
    """Keep mesh-invariant cRPA scratch for the entire mesh."""
    text=replace_once(text,'  static double *****Hop;\n','''  static double *****Hop;
  static int fast_ready=0,fast_max=0,fast_lwork=0,*fast_mp=NULL;
  static double *fast_sv=NULL,*fast_rw=NULL;
  static double complex *fast_sum=NULL,*fast_ev=NULL,*fast_ip=NULL,*fast_basis=NULL,*fast_c2=NULL;
  static dcomplex *fast_work=NULL;
''')
    text=replace_once(text,'  if (strcasecmp(mode,"free")==0){\n    if (crpa_aux)','''  if (strcasecmp(mode,"free")==0){
    if (fast_ready) {
      free(fast_mp);free(fast_sv);free(fast_rw);free(fast_sum);free(fast_ev);
      free(fast_ip);free(fast_basis);free(fast_c2);free(fast_work);
      fast_ready=0;
    }
    if (crpa_aux)''')
    a=text.index('  /* find the total number of CWFs */')
    b=text.index('  work = (dcomplex*)malloc(sizeof(dcomplex)*lwork);',a)+len('  work = (dcomplex*)malloc(sizeof(dcomplex)*lwork);')
    text=text[:a]+'''  if (CRPA_OpenMXInput.enabled && fast_ready) {
    MP2=fast_mp;Max_EVec1_size=fast_max;lwork=fast_lwork;
    sv=fast_sv;rwork=fast_rw;csum_orb=fast_sum;TmpEVec1=fast_ev;
    InProd=fast_ip;InProd_BasisFunc=fast_basis;C2=fast_c2;work=fast_work;
  } else {
'''+text[a:b]+'''
    if (CRPA_OpenMXInput.enabled) {
      if (!MP2||!sv||!rwork||!csum_orb||!TmpEVec1||!InProd||
          !InProd_BasisFunc||!C2||!work||info||lwork<=0)
        CRPA_DriverAbort("CWF scratch allocation/query failed");
      fast_mp=MP2;fast_max=Max_EVec1_size;fast_lwork=lwork;
      fast_sv=sv;fast_rw=rwork;fast_sum=csum_orb;fast_ev=TmpEVec1;
      fast_ip=InProd;fast_basis=InProd_BasisFunc;fast_c2=C2;fast_work=work;
      fast_ready=1;
    }
  }
'''+text[b:]
    text=replace_once(text,'crpa_capture_done:\n  free(csum_orb);','crpa_capture_done:\n  if (!CRPA_OpenMXInput.enabled) {\n  free(csum_orb);')
    text=replace_once(text,'  free(rwork);\n\n  /* mearuring elapsed time */','  free(rwork);\n  }\n\n  /* mearuring elapsed time */')
    text=replace_once(text,'    if (CRPA_ProductionBegin(mpi_comm_level1,&crpa_run,1))','''    if (myid0==Host_ID) {
      printf("[cRPA] Auxiliary mesh %d %d %d: %d representatives; allocating capture\\n",d[0],d[1],d[2],nt);fflush(stdout);
    }
    if (CRPA_ProductionBegin(mpi_comm_level1,&crpa_run,1))''')
    text=replace_once(text,'    crpa_aux=1;\n    kloop=S_knum;','''    if (myid0==Host_ID) {printf("[cRPA] Auxiliary capture allocated\\n");fflush(stdout);}
    crpa_aux=1;
    kloop=S_knum;''')
    text=replace_once(text,'    kloop0++;\n\n  } while ( kloop0<max_num_kloop0 );','''    kloop0++;
    if (CRPA_OpenMXInput.enabled && myid0==Host_ID &&
        (kloop0==1 || kloop0%100==0 || kloop0==max_num_kloop0)) {
      printf("[cRPA] %s k-loop rounds %d/%d elapsed %.3f s\\n",
        crpa_aux?"Auxiliary":"Primary",kloop0,max_num_kloop0,MPI_Wtime()-crpa_start);fflush(stdout);
    }

  } while ( kloop0<max_num_kloop0 );''')
    text=replace_once(text,'  if (CRPA_OpenMXInput.enabled &&\n      CRPA_ProductionFinish','''  if (CRPA_OpenMXInput.enabled && myid0==Host_ID) {
    printf("[cRPA] %s capture aggregation started\\n",crpa_aux?"Auxiliary":"Primary");fflush(stdout);
  }
  if (CRPA_OpenMXInput.enabled &&
      CRPA_ProductionFinish''')
    text=replace_once(text,'    CRPA_DriverAbort("CWF capture failed");','''    CRPA_DriverAbort("CWF capture failed");
  if (CRPA_OpenMXInput.enabled && myid0==Host_ID) {
    printf("[cRPA] %s capture completed %.3f s\\n",crpa_aux?"Auxiliary":"Primary",MPI_Wtime()-crpa_start);fflush(stdout);
  }''')
    return text


def main():
    """Copy only build source files and integrate the native modules."""
    if len(sys.argv)!=2:
        raise SystemExit("usage: prepare_openmx.py AUTHORIZED_OPENMX_SOURCE")
    src=Path(sys.argv[1]).resolve(strict=True)
    here=Path(__file__).resolve().parent
    native=here.parent
    dst=here/"source"
    if dst.exists() or dst.is_symlink():
        raise SystemExit("destination already exists; do not overwrite")
    if src==dst or dst in src.parents or src in dst.parents:
        raise SystemExit("source and destination must be isolated")
    patches={"Input_std.c":lambda t: patch_guide_input(patch_input(t)),
             "DFT.c":patch_dft, "Band_DFT_NonCol_CWF.c":patch_nc_cwf,
             "Cluster_DFT_Col_CWF.c":lambda t: patch_cluster_c1(patch_guide_cluster(t)),
             "Cluster_DFT_NonCol_CWF.c":patch_cluster_nc,
             "Band_DFT_Col_CWF.c":lambda t: patch_fast_cwf(patch_full_poly(patch_cwf(t))),
             "makefile":lambda t: patch_guide_make(patch_make(t))}
    # Check all anchors before creating any destination files.
    edited={name:fn((src/name).read_text(encoding="utf-8")) for name,fn in patches.items()}
    files=[f for f in src.iterdir() if f.is_file() and
           (f.suffix in (".c",".h",".f90",".F90") or f.name=="makefile")]
    elpa=src/"elpa-2018.05.001"
    elpa_files=[f for f in elpa.iterdir() if f.is_file() and
                f.suffix in (".c",".h",".f90",".F90")]
    if any(f.is_symlink() for f in files+elpa_files):
        raise SystemExit("source symlink is unsupported")
    dst.mkdir()
    (dst/elpa.name).mkdir()
    for f in files:
        if f.name in edited:
            (dst/f.name).write_text(edited[f.name],encoding="utf-8")
        else:
            shutil.copyfile(f,dst/f.name)
    for f in elpa_files:
        shutil.copyfile(f,dst/elpa.name/f.name)
    for name in MODULES+["CRPA_Guide"]:
        shutil.copyfile(native/"src"/(name+".c"),dst/(name+".c"))
    for f in (native/"include").glob("CRPA_*.h"):
        if f.name!="CRPA_ElectronicAdapter.h":
            shutil.copyfile(f,dst/f.name)
    print("Prepared",dst,"upstream files",len(files),"ELPA files",len(elpa_files))
    print("Modified:",", ".join(patches),"; native modules:",len(MODULES))
    print("No compilation or execution performed.")


if __name__=="__main__":
    main()
