# Run a native cRPA calculation

## 1. Prepare an input directory

Use a new writable run directory. The example is cubic SrVO3 (a=3.84 Å, PBE, nonmagnetic, SOC off, 3 V t2g CWFs). The shipped 80 Ry input is a benchmark template. To begin, use the provided lightweight preparation recipe, which copies that template and sets the same lightweight parameters as the tested 7³ calculation (SCF 220 Ry, Coulomb 5 Ry, Fourier grid 24/8/16, Lmax4, one q group). This inexpensive example is intended for learning the workflow, not for quantitative material predictions.

```bash
export CRPA_ROOT="$HOME/software/OpenMX-cRPA"
export OPENMX_BIN="$HOME/builds/openmx-crpa-01/native/openmx-derived/source/openmx"
export DFT_DATA="$HOME/software/openmx4.0/DFT_DATA19"
export RUN_DIR="$HOME/calculations/srvo3-crpa-01"
mkdir -p "$(dirname "$RUN_DIR")"
bash "$CRPA_ROOT/scripts/prepare_srvo3.sh" "$DFT_DATA" "$RUN_DIR" light
cd "$RUN_DIR"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_STACKSIZE=256M
export TMPDIR="$RUN_DIR/tmp" TMP="$RUN_DIR/tmp" TEMP="$RUN_DIR/tmp"
# Example for a compatible MPI installation outside Slurm:
mpiexec -n 32 "$OPENMX_BIN" SrVO3_t2g.dat -nt "$OMP_NUM_THREADS" > openmx.log 2>&1
```

This example assumes 128 available CPU cores. Reduce MPI ranks and/or threads to match your allocation (and choose qgroups accordingly). Non-ohtaka launcher options are MPI-site dependent; use the launcher compatible with the linked MPI library. Do not use this mpiexec command on ohtaka; use its Slurm example. Set `DATA.PATH` to a local DFT_DATA19 directory with matching PAO/VPS files. The preparation recipe copies only the six required files. It never overwrites a run directory. An 80 Ry run is prepared by replacing `light` with `production`; that input uses 8 q groups and was benchmarked with 256 MPI ranks × 4 threads.

## 2. OpenMX input

The ordinary OpenMX .dat file specifies structure, PAO basis, SCF, CWF and the two cRPA integration keys:
```text
CWF.Calc on
CWF.Guiding.Orbitals AO
CRPA.Calc on
CRPA.Input crpa.in
```
The sidecar must independently contain `CRPA.Calc on`. Run from the input directory so the relative sidecar and `DATA.PATH` resolve. To run ordinary OpenMX without native cRPA, set the .dat CRPA.Calc off (default). The driver requires a converged NOMD periodic band calculation, uncontracted scalar nonmagnetic PAOs, SOC off, Gamma-centered k mesh, finite temperature and real AO/HO guides. The demonstrated covariant path is narrower: full bands, real AO/Poly guides, static reciprocal direct Coulomb, supported symmetry. Other inputs may be rejected. Use the verified example as a starting point.

### Correlated orbitals

The sample uses the V species shortcut:
```text
CWF.Guiding.T2G on
CWF.T2G.Radial.First 0
CWF.T2G.Radial.Second 1
CWF.T2G.Weight.First 1.0
CWF.T2G.Weight.Second 0.5
```
The radial indices here are zero-based. The first index selects the first radial d shell; second=-1 and second weight=0 omit the second shell. The order is dxy, dxz, dyz for each V atom. For a general real linear combination, remove all shortcut settings and use:
```text
<CWF.Guiding.Linear
 V dxy d1:dxy 1.0 d2:dxy 0.5
 V dxz d1:dxz 1.0 d2:dxz 0.5
 V dyz d1:dyz 1.0 d2:dyz 0.5
CWF.Guiding.Linear>
```
One row is one guide of one species. Here d1/d2 are **one-based** radial labels. Coefficients must be finite and nonzero, each AO term unique, and the guide columns linearly independent. Do not combine this with ordinary CWF.Guiding.AOs or the T2G shortcut. Coordinates refer to global Cartesian axes. Linear guides are AO-only, real, species-based, and do not support CWF energy decomposition. The sample Poly disentanglement window is in eV relative to the chemical potential according to the OpenMX CWF convention; preserve it when reproducing the benchmark.

## 3. Sidecar input reference

Keywords are case-sensitive in `crpa.in`, separated by whitespace. Use # for comments. Unknown keys and repeated scalar keys are errors. Frequency and R may be repeated. The table lists input keywords and supported values. Not all combinations are supported; follow the restrictions for each method.

| Keyword | Example | Meaning |
|---|---|---|
| CRPA.Calc | on | Sidecar enable |
| CRPA.Mode | cRPA | cRPA or RPA |
| CRPA.Subspace.Method | weighted | Required for cRPA; weighted exclusion |
| CRPA.Num.Bands | 70 | Captured KS band count; must match the supported window/mesh contract |
| CRPA.Qgrid | 13 13 13 | Main q mesh; match the CWF/main k mesh |
| CRPA.Qzero.Split | 2 2 2 | Even positive midpoint subdivision of Gamma cell; auxiliary mesh derived internally (52³ for 13³ and split2) |
| CRPA.Symmetry | covariant | auto (default), covariant, time_reversal_only, none |
| CRPA.Coulomb.Method | reciprocal | reciprocal or ewald |
| CRPA.Coulomb.Cutoff.Ry | 80.0 | Reciprocal Coulomb basis energy cutoff in Ry |
| CRPA.Dielectric.Cutoff.Ry | 40.0 | Optional positive screening cutoff in Ry, no greater than the Coulomb cutoff; smaller values require static reciprocal direct |
| CRPA.Coulomb.Factor | direct | direct or cholesky; tested example direct |
| CRPA.Coulomb.Fourier.Grid | 96 20 40 | Radial/polar/azimuthal quadrature sizes |
| CRPA.Coulomb.Fourier.Lmax | 8 | Multipole cutoff (parser 0–16) |
| CRPA.Coulomb.Fourier.DK | 0.05 | Radial transform interpolation spacing in bohr^-1 |
| CRPA.Product.Tolerance | 1e-6 | Product cutoff in Ha |
| CRPA.Product.CholeskyTrace | 1e-6 | Trace tolerance in Ha; when positive must not exceed product tolerance |
| CRPA.Solver.Block | 32 | ScaLAPACK block dimension, positive for reciprocal path |
| CRPA.Qgroups | 8 | q communicator groups; default 1; choose compatible with rank count |
| CRPA.Cache.MiB | 256 | Cache budget in MiB, not total RSS |
| CRPA.Transition.Block | 256 | Transition batch parameter (default32) |
| CRPA.Frequency.Tile | 1 | Frequency batching (default1) |
| CRPA.Frequency | 0.0 0.0 | Complex energy z in eV (real part arbitrary; imaginary part ≥0); one or more entries |
| CRPA.R | 0 0 0 | Integer lattice translation, repeat as needed |

For the Ewald alternative the parser requires CRPA.Coulomb.Grid (radial/polar/azimuth sizes) and CRPA.Coulomb.Ewald (eta in bohr^-1, rcut in bohr, gcut in bohr^-1), not the reciprocal-specific keys. Use the reciprocal direct method for the documented static examples. The explicit covariant mode generates symmetry-consistent electronic states; it is not a generic toggle guaranteed for every structure or window. Auto selects symmetry automatically and is not equivalent to forcing covariant. Inspect logs for actual accepted operations and representative counts. Complex-frequency input is available; the demonstrated material calculations are static. Establish numerical accuracy independently before using dynamic response.

## 4. Output and successful completion

The driver writes `System.Name.crpa.U` to the OpenMX output directory; all entries are complex. Comment headers contain mesh, band/CWF count, chemical potential, kBT, Coulomb settings, timing and 1-based CWF labels/guide centers (bohr; not computed Wannier charge centroids). The file has 18 whitespace-separated columns:
```text
R1 R2 R3 a b c d z_real_eV z_imag_eV
bare_re_Ha bare_im_Ha screened_re_Ha screened_im_Ha
bare_re_eV bare_im_eV screened_re_eV screened_im_eV kind
```
Each record is one line (the display above is wrapped). Orbital indices a,b,c,d are 1-based; R is in lattice-vector units. For R=0, a=c,b=d is U if a=b, Uprime otherwise; a=d,b=c with a≠b is J. For R≠0, a=c,b=d is V. Remaining rows are tensor. This file includes all elements, not separate J/V files. With 3 CWFs, 4 translations and 1 frequency it contains 3^4 × 4 = 324 data rows. Preserve the complex components and orbital order in comparisons.

Check program exit status, `The calculation was normally finished.` in openmx.log, and the final `# CRPA_COMPLETE` marker. For the supplied uncontracted periodic band example, confirm SCF convergence (the printed NormRD is the square root of the absolute internal residual; the internal density criterion is NormRD_display² < 10 × scf.criterion and the energy criterion is dUele < scf.criterion). Other solver modes may use different criteria. Use capture_s and calculation_s for timing scope and the maximum-rank Total Computational Time for overall OpenMX time. Parallel q-group stage sums are not wall time. The ordinary OpenMX SCFOUT and CWF outputs remain available.

## 5. Scientific use

Converge k/q meshes, auxiliary subdivision, band/basis choice, Coulomb cutoff, quadrature, Lmax and radial interpolation independently for the material. The sample's 5 Ry and 80 Ry results are not interchangeable. Weighted cRPA, a specific CWF subspace and finite-temperature treatment must be specified when comparing with RESPACK or literature. The native and plane-wave dielectric representations differ; a matching numerical cutoff does not establish the same approximation. The calculation runs directly within OpenMX; no external wavefunction conversion is required.

## 6. Optional reduced dielectric basis

Keep CRPA.Coulomb.Cutoff.Ry at the full reference value. For a static reciprocal direct calculation, add CRPA.Dielectric.Cutoff.Ry 40.0 to crpa.in (illustrative only for the 80 Ry template). Do not add it to the 5 Ry lightweight example. Omit the key or set it equal to the full reciprocal cutoff for full screening; explicit dielectric cutoff is not supported for Ewald. A reduced cutoff does not support nonzero complex frequencies or reciprocal Cholesky. Check the output dielectric_approximation header and compare the entire relevant complex tensor against the full reference. A smaller screening cutoff can leave substantial material-dependent errors even when the bare interaction is unchanged. See [method](METHOD.md).
