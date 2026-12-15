# Installation (Linux CPU)

## Dependencies and supported toolchains

Obtain the OpenMX 4.0 CPU source, patch 4.0.1 and DFT_DATA19 from the [official distribution](https://www.openmx-square.org/download.html). Follow the [upstream library requirements](https://openmx-square.org/openmx_man4.0/s4_1_required-libraries.html): MPI, ScaLAPACK/BLACS, FFTW3 (or the corresponding supported MKL interface), C and Fortran compilers. The native cRPA modules use C11, MPI, OpenMP, BLAS/LAPACK/ScaLAPACK, including mkl_cblas.h, mkl_lapacke.h, mkl_service.h and mkl_dfti.h. The current integrated code therefore directly depends on MKL; a pure FFTW/Netlib replacement requires a port, not only changing the linker flags. Preserve the bundled ELPA sources and compatible Fortran ABI.

| Toolchain | Status |
|---|---|
| Linux x86-64, Intel oneAPI 2023.0.0 (icc/ifort 2021.8, Intel MPI 2021.8, MKL LP64) | Previous public revision: official 4.0.1 clean build and SrVO3 light run; v0.2.0 source: successful incremental build and one-band La2CuO4 B1 run on ohtaka |
| Other Linux with matching classic Intel toolchain | Not tested on other systems |
| GCC/GFortran + Open MPI/MPICH + ScaLAPACK/BLACS + FFTW/LAPACKE | Not yet qualified; adapt upstream makefile and check cRPA-specific MKL interfaces and ABI; do not assume drop-in replacement |
| New oneAPI with icx/ifx, Windows native, Apple Silicon, GPU | Not tested for this extension |

Python 3.6+ and GNU make are needed for source preparation. Git is useful for obtaining source, not required by the build/run recipes after export. Use a mutually compatible MPI and BLAS integer ABI (LP64 in the demonstrated configuration). Do not mix MPI implementations or link MKL sequential when evaluating threaded local Gram performance. Use the official CPU 4.0 distribution and patch 4.0.1 for the demonstrated recipe. Other upstream versions are not qualified by this build.

## Build from OpenMX source

Download the CPU distribution and patch 4.0.1 from the official site. Extract the distribution, apply the patch according to its official instructions to a separate copy, and point OPENMX_SOURCE to that copy's source directory. Retain the unmodified archive and upstream notices. Run on Linux with the required environment loaded (on HPC, use an allocation). From the OpenMX-cRPA directory:

```bash
# Set paths to directories you own.
export OPENMX_SOURCE="$HOME/software/openmx4.0.1/source"
export BUILD_ROOT="$HOME/builds/openmx-crpa-01"
# Activate a compatible Intel oneAPI compiler, MPI and MKL first.
command -v mpiicc mpiifort
test -n "$MKLROOT"
mkdir -p "$(dirname "$BUILD_ROOT")"
bash scripts/build.sh "$OPENMX_SOURCE" "$BUILD_ROOT"
```

The build root must not exist. The wrapper copies the small integration inputs into an isolated staging directory, runs the existing source preparer, applies the two covariant patches, and invokes `make -j1 openmx` with the parallel MKL link override. It never overwrites upstream or a previous build. The serial first build respects the bundled ELPA module dependencies. Compiler flags are inherited from the preparer, including `-O3 -march=core-avx2 -qopenmp -fcommon`; the recipe therefore targets AVX2-capable x86-64. For a different CPU architecture, adapt the compiler flags and toolchain before building. Build output is `$BUILD_ROOT/native/openmx-derived/source/openmx`; logs are `$BUILD_ROOT/build.log` and `$BUILD_ROOT/ldd.log`.

If source preparation reports a missing or nonunique anchor, check the upstream version and patch. Do not force a replacement. Build from the documented OpenMX 4.0.1 source in a fresh directory. Intel warning #167 concerning const-qualified multidimensional array pointers may appear with the classic compiler; the historical clean build and light calculation completed with these warnings. Check compiler errors and unresolved libraries in the build logs.

### What the integration changes

The preparer modifies Input_std.c, DFT.c, Band_DFT_Col_CWF.c, Cluster_DFT_Col_CWF.c and the makefile in the isolated copy. It adds the integrated CRPA modules and their headers. The build script applies the symmetry integration patches and selects parallel MKL LP64 with Intel MPI BLACS. No external plane-wave data or Wannier conversion is needed.

### First calculation and troubleshooting

Check that the executable exists and is executable, compilation returned zero, and `ldd` reports no unresolved dependencies. Follow the [lightweight SrVO3 example](USAGE.md) to run your first cRPA calculation. If compilation fails, inspect the first compiler or linker error in build.log. If ldd reports missing libraries, load the same compatible compiler, MPI and MKL environment used for the build. On ohtaka use the [SKILL](../skills/openmx-crpa-ohtaka/SKILL.md) for modules and Slurm.

## License notices and source identity

Retain the original upstream distribution and its copyright, license and ELPA notices. The source preparer copies build files, not every upstream notice file. Do not redistribute the generated source tree or ELF without fulfilling applicable licensing obligations. Confirm the exact compatible upstream CPU release and patch before a fresh build.

OpenMX 4.0 CPU (2026-04-26) with patch 4.0.1 (2026-05-08) is the demonstrated upstream base. Obtain the original distribution and patch separately; the integrated source is generated locally. See THIRD_PARTY_NOTICES.md in the repository root.

## Updating to v0.2.0

Use a new isolated build directory with the same official upstream version and matching DFT_DATA19. Changes to capture/input structures require rebuilding against this version; do not reuse objects from earlier public releases. The successful F2 incremental build reused compatible development objects and rebuilt two changed translation units without warnings. A fresh clean build of this publication package has not been performed. Ordinary installation and execution do not require a reference-comparison harness.
