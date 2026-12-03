#!/usr/bin/env python3
"""Enable the OpenMX-only covariant entry point in the derived makefile."""
from pathlib import Path
import sys


def apply(path):
    """Update only the CRPA_Main.o recipe, preserving other build rules."""
    source = path.read_text(encoding="utf-8")
    old = ("CRPA_Main.o: CRPA_Main.c $(CRPA_HEADERS) openmx_common.h\n"
           "\t$(CC) -DCRPA_SCALAPACK -std=c11 -I. -c $< -o $@")
    new = old.replace("-DCRPA_SCALAPACK", "-DCRPA_SCALAPACK -DCRPA_OPENMX")
    if source.count(new) == 1:
        return
    if source.count(old) != 1:
        raise ValueError("Expected exactly one CRPA_Main.o recipe")
    path.write_text(source.replace(old, new, 1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: patch_openmx_covariant_makefile.py makefile")
    apply(Path(sys.argv[1]))
