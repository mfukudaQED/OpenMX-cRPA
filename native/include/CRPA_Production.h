#ifndef CRPA_PRODUCTION_H
#define CRPA_PRODUCTION_H
#include "CRPA_CWF_Capture.h"

/* Phase 2 input adapter. All precision settings are explicit. The ordinary
   OpenMX input hook is proposed separately; this reader accepts a small
   cRPA sidecar using the same CRPA.* names. Frequencies are converted to Ha. */
typedef struct {
  int enabled,nb,qdims[3],split[3],mode,block,solver_block,frequency_tile,ngroups;
  int nfreq,nR,symmetry;
  CRPA_EwaldOptions ewald;
  double cutoff,chol_trace_tol;
  size_t cache_bytes;
  dcomplex *frequency;
  int (*R)[3];
} CRPA_RunInput;

void CRPA_RunInputFree(CRPA_RunInput *in);
/* Collective, root reads path. All ranks receive identical owned settings.
   out must be empty. CRPA.Calc off (or absent) is a no-op. */
int CRPA_RunInputRead(MPI_Comm comm,int root,const char *path,CRPA_RunInput *out);

typedef struct {
  CRPA_GammaPlan plan;
  double origin[2][3];
  int nao,nb,nw,active,completed;
  CRPA_Capture primary,auxiliary;
} CRPA_Production;
typedef struct {
  const char *label;
  double center[3]; /* Cartesian bohr, in actual CWF column order */
  int guide_center; /* 1: guide reference position, not Wannier centroid */
} CRPA_CWFInfo;

/* Prepare after the actual main CWF mesh and band window are known.
   Capture one mesh at a time; the parent owns this structure. */
int CRPA_ProductionPrepare(MPI_Comm comm,const CRPA_RunInput *in,
     const int kdims[3],const double origin[3],int nao,int min_band,int max_band,
     int nw,CRPA_Production *run);
void CRPA_ProductionFree(CRPA_Production *run);
/* stage=0 primary; stage=1 refined auxiliary. Parent collective. */
int CRPA_ProductionBegin(MPI_Comm comm,CRPA_Production *run,int stage);
/* Noncollective in the actual owning CWF k-world. */
int CRPA_ProductionK(CRPA_Production *run,int leader,const double k[3],
     const double *E,int multiplicity,CRPA_LocalMatrix C,CRPA_LocalMatrix A,
     CRPA_LocalMatrix U);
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
     const char *path,double capture_seconds);
#endif
#endif
