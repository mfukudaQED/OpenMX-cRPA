#ifndef CRPA_GUIDE_H
#define CRPA_GUIDE_H
#include <complex.h>
#include <stddef.h>

/* Column-major [nao,nw]. Normalize complex coefficient columns and reject
 * dependent columns without changing the input or output on failure. */
int CRPA_GuideNormalize(size_t nao,size_t nw,const double complex *in,
                        double complex *out);
void CRPA_GuideRead(void);
int CRPA_GuideActive(void);
int CRPA_GuideFill(int species,int nao,int nw,double *out);
const char *CRPA_GuideLabel(int species,int column);
#endif
