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
  double **crpa_eigen_spins[1];
  int *crpa_weights=NULL;
''')
    anchor = '  My_NZeros = (int*)malloc(sizeof(int)*numprocs0);'
    text = replace_once(text, anchor, '''  if (CRPA_OpenMXInput.enabled) {
    const int dims[3]={knum_i,knum_j,knum_k};
    const double origin[3]={0.0,0.0,0.0};
    crpa_start=MPI_Wtime();
    if (CRPA_ProductionPrepare(mpi_comm_level1,&CRPA_OpenMXInput,dims,origin,
                               n,MinN,MaxN,TNum_CWFs,&crpa_run) ||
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
        (size_t)nk>SIZE_MAX/sizeof(*crpa_eigen_rows)) bad=1;
    if (!bad) {
      crpa_xyz=malloc((size_t)3*nk*sizeof(double));
      crpa_weights=malloc((size_t)nk*sizeof(int));
      crpa_eigen_rows=malloc((size_t)nk*sizeof(*crpa_eigen_rows));
      crpa_eigen=calloc((size_t)n+1,sizeof(double));
      bad=!crpa_xyz||!crpa_weights||!crpa_eigen_rows||!crpa_eigen;
    }
    if (MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS||all)
      CRPA_DriverAbort("auxiliary k metadata allocation failed");
    if (MPI_Allreduce(&nwld,&worlds,1,MPI_INT,MPI_MAX,mpi_comm_level1)!=MPI_SUCCESS)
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
      crpa_eigen_rows[nt]=crpa_eigen;
      nt++;
    }
    if (worlds<1||nt<worlds) CRPA_DriverAbort("invalid auxiliary k-world layout");
    crpa_eigen_spins[0]=crpa_eigen_rows;EIGEN=crpa_eigen_spins;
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
      if (CRPA_ProductionK(&crpa_run,myid2==0,kv,EIGEN[sp][kloop]+1,
                            (int)weight_kpoint,cv,av,uv)) {
        (crpa_aux?&crpa_run.auxiliary:&crpa_run.primary)->failed=1;
      }
      if (crpa_aux) goto crpa_capture_done;
    }
''')
    text = replace_once(text, '  free(csum_orb);','crpa_capture_done:\n  free(csum_orb);')
    return text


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
    extra+="Input_std.o DFT.o Band_DFT_Col_CWF.o: $(CRPA_HEADERS)\n"
    # The upstream explicit recipes use CC, not CPPFLAGS.
    extra+="Input_std.o DFT.o Band_DFT_Col_CWF.o: CC += -DCRPA_OPENMX\n"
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


def patch_guide_make(text):
    """Add only the guide object and its consumer dependency."""
    text = replace_once(text, "OBJS += $(CRPA_OBJS)\n",
                        "OBJS += $(CRPA_OBJS) CRPA_Guide.o\n")
    anchor = "openmx:\t$(OBJS)"
    # Keep the default OpenMX target and the existing build ABI.
    return replace_once(text, anchor, """Cluster_DFT_Col_CWF.o: CRPA_Guide.h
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
             "DFT.c":patch_dft, "Cluster_DFT_Col_CWF.c":patch_guide_cluster,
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
