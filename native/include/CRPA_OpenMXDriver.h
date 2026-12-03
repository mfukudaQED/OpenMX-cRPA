#ifndef CRPA_OPENMX_DRIVER_H
#define CRPA_OPENMX_DRIVER_H
#include "CRPA_Production.h"
extern CRPA_RunInput CRPA_OpenMXInput;
void CRPA_DriverRead(int enabled,const char *path);
void CRPA_DriverCheck(void);
void CRPA_DriverAbort(const char *message);
void CRPA_DriverOutput(CRPA_Production *run,const int *MP,double start);
void CRPA_DriverCovariant(CRPA_Production *run,const int *MP,const int *order_GA,
    int nHS,const double *H1,const double *S1,int poly_min,int poly_max);
#endif
