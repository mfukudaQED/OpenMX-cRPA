#!/usr/bin/env python3
"""Connect the explicit private covariant capture after ordinary CWF output."""
from pathlib import Path
import sys


def apply(path):
    """Insert the one reviewed hook into an isolated OpenMX CWF source."""
    source = path.read_text(encoding="utf-8")
    anchor = "  if (CRPA_OpenMXInput.enabled && !crpa_aux) {\n    int nwld=myworld2+1"
    replacement = """  if (CRPA_OpenMXInput.enabled && !crpa_aux && !crpa_run.nspinor &&
      CRPA_OpenMXInput.symmetry==CRPA_SYMMETRY_COVARIANT) {
    CRPA_DriverCovariant(&crpa_run,MP,order_GA,size_H1,H1,S1,
                        crpa_poly_min,crpa_poly_max);
    CRPA_DriverOutput(&crpa_run,MP,crpa_start);
  } else if (CRPA_OpenMXInput.enabled && !crpa_aux) {
    int nwld=myworld2+1"""
    if source.count(anchor) != 1:
        raise ValueError("Expected unmodified auxiliary CWF hook")
    path.write_text(source.replace(anchor, replacement, 1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: patch_openmx_covariant.py Band_DFT_Col_CWF.c")
    apply(Path(sys.argv[1]))
