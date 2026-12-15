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
export OMP_NUM_THREADS=4
unset MKL_NUM_THREADS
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
The sidecar must independently contain `CRPA.Calc on`. Run from the input directory so the relative sidecar and `DATA.PATH` resolve. To run ordinary OpenMX without native cRPA, set the .dat CRPA.Calc off (default). The driver requires converged NOMD, uncontracted PAOs, periodic Gamma-centered Band or supported isolated Cluster, and ordinary supported occupation/capture settings. See Section 7 for extended modes and restrictions. The scalar covariant path remains narrower: complete bands, real AO/Poly guides and static reciprocal direct Coulomb.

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
| CRPA.Coulomb.Method | reciprocal | reciprocal, ewald, or isolated |
| CRPA.Coulomb.Cutoff.Ry | 80.0 | Reciprocal Coulomb basis energy cutoff in Ry |
| CRPA.Dielectric.Cutoff.Ry | 40.0 | Optional positive screening cutoff in Ry, no greater than the Coulomb cutoff; smaller values require static reciprocal direct |
| CRPA.Coulomb.Factor | direct | direct or cholesky; tested example direct |
| CRPA.Coulomb.Fourier.Grid | 96 20 40 | Radial/polar/azimuthal quadrature sizes |
| CRPA.Coulomb.Fourier.Lmax | 8 | Multipole cutoff (parser 0–16) |
| CRPA.Coulomb.Fourier.DK | 0.05 | Radial transform interpolation spacing in bohr^-1 |
| CRPA.Product.Tolerance | 1e-6 | Product cutoff in Ha |
| CRPA.Product.CholeskyTrace | 1e-6 | Trace tolerance in Ha; when positive must not exceed product tolerance |
| CRPA.Solver.Block | 32 | ScaLAPACK block dimension; positive for periodic selected output, 0 for supported isolated root-dense path |
| CRPA.Qgroups | 8 | q communicator groups; default 1; choose compatible with rank count |
| CRPA.Cache.MiB | 256 | Cache budget in MiB, not total RSS |
| CRPA.Transition.Block | 256 | Transition batch parameter (default32) |
| CRPA.Frequency.Tile | 1 | Frequency batching (default1) |
| CRPA.Frequency | 0.0 0.0 | Complex energy z in eV (real part arbitrary; imaginary part ≥0); one or more entries |
| CRPA.R | 0 0 0 | Integer lattice translation, repeat as needed |

For the Ewald alternative the parser requires CRPA.Coulomb.Grid (radial/polar/azimuth sizes) and CRPA.Coulomb.Ewald (eta in bohr^-1, rcut in bohr, gcut in bohr^-1), not the reciprocal-specific keys. Use the reciprocal direct method for the documented static examples. The explicit covariant mode generates symmetry-consistent electronic states; it is not a generic toggle guaranteed for every structure or window. Auto selects symmetry automatically and is not equivalent to forcing covariant. Inspect logs for actual accepted operations and representative counts. Complex-frequency response has lightweight functional examples; converge frequencies, broadening, and numerical parameters independently for the material. Reduced dielectric cutoff remains static-only.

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

## 7. Extended modes and independent target selection

### Core sidecar settings

Use complete examples, not only the following fragments. CRPA.Mode is RPA or cRPA; the latter uses CRPA.Subspace.Method weighted. Bare interactions accompany screened ones. CRPA.Num.Bands is the captured KS count, including both spinor components where appropriate; the supported extended examples use complete KS states. In periodic mode use a compatible Gamma-centered main k mesh, CRPA.Qgrid and CRPA.Qzero.Split, reciprocal Coulomb/Fourier parameters, CRPA.R, and solver settings from the example. In isolated mode use CRPA.Coulomb.Method isolated and CRPA.Coulomb.Grid with the isolated Fourier parameters; omit periodic mesh, Ewald and Gamma settings. The only allowed R is (0,0,0), supplied automatically if omitted.

```text
CRPA.Frequency 0.0 0.0
CRPA.Frequency 0.0 2.0
CRPA.Frequency 0.75 0.5
```

Both frequency components are in eV; imaginary part must be nonnegative. (0,0) is the exact static branch. Nonzero frequency uses the complex solve. The example grids/cutoffs are lightweight functionality examples, not converged material parameters.

### Select only required interaction elements

```text
CRPA.Output.Mode selected
CRPA.Output.Element 1 1 1 1
CRPA.Output.Element 1 2 1 2
CRPA.Output.Element 1 2 2 1
```

Alternatively choose one preset, not an explicit list together with a preset:

```text
CRPA.Output.Mode selected
CRPA.Output.Preset hubbard
```

- hubbard: direct terms at all requested R and exchange at R=0.
- onsite: all four-index combinations within the same known site/group at R=0.
- distance: direct terms within the cutoff in angstrom; requires CRPA.Output.Distance.Ang, for example 5.0.

Use 1-based CWF indices. The output includes real/imaginary components in Ha and eV. Selection applies to every frequency; preset rows are filtered for each R. Default full output remains unchanged. Same-capture I2 full/selected agreement is at roundoff level. For independent calculations, check that the same physical CWF target is obtained, particularly with density-matrix-derived HO guides. Independent I2 SCF/CWF calculations differed by several meV; the cause has not been established.

AO/HO reference centers are atom positions; MO centers are the mean position of the declared atom group, not Wannier charge centers. Explicit complex NC guides use existing CRPA.Guide.Term guide atom ao spin R1 R2 R3 re im; spin is 0 or 1. CRPA.Guide.Center guide site x y z supplies a positive site ID and reference coordinates in bohr. With no supplied center the guide can use explicit elements or hubbard, but not onsite/distance. Read the CWF and CWF_SITE header comments for ordering, center type and site/group ID. For a periodic MO group spanning a boundary, the reference is the existing unwrapped-input arithmetic mean; choose the input geometry consistently. The full tensor's legacy kind labels remain unchanged; use actual indices and metadata to interpret interactions.

### Supported combinations and limitations

- Periodic scalar static covariant AO/Poly and its existing distributed auxiliary coefficients remain as before. For scalar dynamic selected output use CRPA.Symmetry none.
- Periodic CL/NC/SOC: ordinary full q with CRPA.Symmetry none and replicated auxiliary coefficients. Existing spinor auto symmetry may reduce finite q when electronic closure holds; Gamma quadrature remains full. For ordinary nonmagnetic SOC keep CRPA.Numerical.TRProjection off (default); the opt-in TR optimization is not established for GaAs.
- Periodic selected output requires reciprocal direct and CRPA.Solver.Block > 0. Dynamic reduced dielectric cutoff and distributed auxiliary coefficients remain unsupported.
- Isolated selected output supports the existing supplied-L root-dense (Solver.Block 0) and distributed (positive block) solvers; use one q group, no periodic symmetry, no numerical TR projection. Open-shell fixed-N and closed-shell physical conventions remain unchanged.
- General explicit complex guides require NC, with or without SOC. The upstream CWF plotting/export and energy decomposition must be disabled for such guides. Contracted PAOs, spin spirals and other unsupported modes remain restricted.

See [METHOD](METHOD.md) and [selected-output examples](../native/examples/P1_selected/README.md). The final material convergence should be chosen for the research question; no extra verification step is inserted into normal execution.

### Independent target CWF selection

Optional sidecar settings (one full-CWF column per line, one-based), for example selecting columns 1 and 2 from a larger construction:

```text
CRPA.Subspace.Method weighted
CRPA.Target.Orbital 1
CRPA.Target.Orbital 2
CRPA.Symmetry none
# Optional: CRPA.Target.Erange -5.0 5.0
```

Choose the actual indices from your construction and the complete captured KS count. For CL, select both spin partners of each spatial orbital.

- Omit all Target.Orbital entries to select all construction columns. Explicit complete selection is equivalent to omission; selected columns are sorted, and duplicates or out-of-range indices are errors. CL requires the up/down pair (2j-1, 2j) of each selected spatial orbital. NC/SOC selects spinor columns, not spin projections.
- Optional Target.Erange takes finite increasing numerical bounds in eV relative to the common chemical potential, inclusive at both ends. It masks only the selected-projector weight in cRPA. Omit it for ordinary orbital-weighted cRPA. It is invalid in RPA mode. It does not define the construction interval or the KS response band count.
- Nontrivial selection or a window requires the complete KS basis, ordinary capture, replicated auxiliary coefficients, and symmetry none or auto (explicit fallback to none). Explicit covariant, time_reversal_only and numerical TR projection are rejected for this new path. NM/CL/NC(SOC), periodic/isolated use the same selector subject to existing mode restrictions.
- Output.Element and presets use compact target indices (1 through target_nw). The header records CWF_construction_nw, target_nw, CWF_TARGET compact-to-full mapping, and optional target_Erange_eV. The selected external orbitals and bare interactions do not depend on Target.Erange.
- The target-subspace functionality has successful lightweight examples. Build this release in a fresh build directory; do not mix old-layout objects with the new capture and input structures.

## 8. Optional overlap and timing diagnostics

```text
CRPA.Coulomb.OverlapCheck on
CRPA.Timing.Detailed on
```

Both options default to off. OverlapCheck applies to the scalar primary periodic reciprocal mesh; it compares the quadrature-based KS overlap against identity at K=0, and does not alter the calculation or impose a threshold. Detailed timing applies to the periodic reciprocal high-G path and reports stage timings and root-local F1/F2 reuse counters. The maximum-rank stage times are not additive wall times. F2 is automatic; no additional keyword is needed. See [one-band La2CuO4](../native/examples/M6a_La2CuO4_oneband/README.md) and [Release Notes](../RELEASE_NOTES.md).

For a reproducible normal calculation, use one complete input pair from [the examples index](../native/examples/README.md), a fresh run directory and the compatible DFT_DATA19 data. Do not use test-only internal drivers or impose extra verification steps.
