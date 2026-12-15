#ifndef CRPA_PRODUCTION_H
#define CRPA_PRODUCTION_H
#include "CRPA_CWF_Capture.h"

/* Phase 2 input adapter. All precision settings are explicit. The ordinary
   OpenMX input hook is proposed separately; this reader accepts a small
   cRPA sidecar using the same CRPA.* names. Frequencies are converted to Ha. */
/* User-specified localized trial orbital in cell R; atom/PAO/guide
   are one-based, spin is 0 (up) or 1 (down). */
typedef struct {int guide,atom,ao,spin,R[3];dcomplex coefficient;} CRPA_GuideTerm;
typedef struct {int guide,site;double center[3];} CRPA_GuideCenter;
typedef struct {
  int enabled,nb,qdims[3],split[3],mode,block,solver_block,frequency_tile,ngroups;
  int nfreq,nR,symmetry,output_selected,noutput,output_preset,distribute_aux_c,nguide_terms,nguide_centers;
  int isolated; /* C1: finite molecular boundary, not periodic Gamma. */
  int numerical_tr; /* Explicit nonmagnetic NC/SOC numerical TR projection. */
  int ntarget,target_window;
  double target_emin,target_emax; /* Hartree relative to the common chemical potential. */
  double output_distance_ang;
  CRPA_EwaldOptions ewald;
  double cutoff,chol_trace_tol;
  size_t cache_bytes;
  dcomplex *frequency;
  int (*R)[3];
  int (*output)[4]; /* One-based input indices, ordered as the dense output. */
  int *target; /* One-based full CWF indices, sorted. */
  CRPA_GuideTerm *guide_terms;
  CRPA_GuideCenter *guide_centers;
  double output_lattice[3][3]; /* Root-only cell rows in bohr for distance selection. */
} CRPA_RunInput;

void CRPA_RunInputFree(CRPA_RunInput *in);
/* Collective, root reads path. All ranks receive identical owned settings.
   out must be empty. CRPA.Calc off (or absent) is a no-op. */
int CRPA_RunInputRead(MPI_Comm comm,int root,const char *path,CRPA_RunInput *out);

typedef struct {
  CRPA_GammaPlan plan;
  double origin[2][3];
  int nao,nb,nw,active,completed,nspinor,collinear,soc,numerical_tr;
  int nw_full,target_active,target_window;
  double target_emin,target_emax;
  int *full_to_target; /* Zero-based compact index or -1; NULL for identity. */
  CRPA_Capture primary,auxiliary;
} CRPA_Production;
typedef struct {
  const char *label;
  double center[3]; /* Cartesian bohr, in actual CWF column order */
  int guide_center; /* 1: guide reference position, not Wannier centroid */
  int atom; /* Physical guide atom index, not inferred from its position. */
} CRPA_CWFInfo;

/* Prepare after the actual main CWF mesh and band window are known.
   Capture one mesh at a time; the parent owns this structure. */
int CRPA_ProductionPrepare(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run);
int CRPA_ProductionPrepareSpinor(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run);
int CRPA_ProductionPrepareCollinear(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run);
void CRPA_ProductionFree(CRPA_Production *run);
/* stage=0 primary; stage=1 refined auxiliary. Parent collective. */
int CRPA_ProductionBegin(MPI_Comm comm,CRPA_Production *run,int stage);
/* Noncollective in the actual owning CWF k-world. */
int CRPA_ProductionK(CRPA_Production *run,int leader,const double k[3],
     const double *E,int multiplicity,CRPA_LocalMatrix C,CRPA_LocalMatrix A,
     CRPA_LocalMatrix U);
int CRPA_ProductionCollinearK(CRPA_Production *run,int spin,int leader,const double k[3],
     const double *E,int multiplicity,CRPA_LocalMatrix C,CRPA_LocalMatrix A,CRPA_LocalMatrix U);
/* Parent collective after the entire k-loop, with the converged ChemP/Beta. */
int CRPA_ProductionFinish(MPI_Comm comm,CRPA_Production *run,double mu,double beta);

/* Root writes one self-describing full complex tensor and labels the
   onsite U/Uprime/J and intercell direct V entries. No intercell exchange
   is inferred from U_abba(R). Path is caller-selected, not overwritten. */
int CRPA_WriteInteractions(const char *path,const CRPA_RunInput *in,
     const CRPA_Production *run,const CRPA_CWFInfo *info,
     const dcomplex *bare,const dcomplex *screened,double capture_seconds,
     double calculation_seconds);
#ifdef CRPA_OPENMX
/* Call on the parent after both stages; root alone writes output. */
int CRPA_OpenMXProductionRun(MPI_Comm comm,int root,const CRPA_RunInput *in,
     const CRPA_Production *run,const int *MP,const CRPA_CWFInfo *info,
     const char *path,double capture_seconds,const double lattice[3][3]);
#endif
#endif
