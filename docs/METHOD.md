# Method and limitations

## Localized-orbital representation

OpenMX-cRPA uses the OpenMX PAO basis and Kohn–Sham coefficients to form transition densities. The correlated orbitals are closest Wannier functions (CWFs). Reciprocal Coulomb factors are evaluated using PAO-pair Fourier integrals and the periodic Coulomb kernel, without exporting Kohn–Sham wavefunctions to an external plane-wave representation.

## Constrained screening

The constrained polarization is P^r = P - P^d, where P^d denotes the target-subspace contribution defined by the weighted cRPA prescription. The target-space definition, band manifold and finite-temperature occupations are part of the physical model.

Let B denote the Coulomb factor and F the transformation into CWF pair products. In the Coulomb factor basis, define D = B^H F and K = B^H P^r B. The bare and screened interaction matrices are

```math
U_{\mathrm{bare}}=D^\dagger D,\qquad
W^r=D^\dagger(I-K)^{-1}D.
```

The output retains all complex four-index interaction elements, including onsite direct and exchange interactions and intercell terms. See [Usage](USAGE.md) for the index and unit conventions.

## Separate dielectric and Coulomb cutoffs

For static reciprocal direct screening, split the reciprocal columns of B into a low-energy part B_L and a remaining high-energy part B_H. Define D_L = B_L^H F and K_L = B_L^H P^r B_L.

```math
W_L=U_{\mathrm{bare}}+
D_L^\dagger\left[(I-K_L)^{-1}-I\right]D_L.
```

The full bare tensor includes the low- and high-energy contributions. Screening and coupling involving omitted high-energy columns are approximated. This is different from lowering the full Coulomb cutoff, and preserving the bare interaction does not guarantee convergence of the screened tensor.

Set `CRPA.Coulomb.Cutoff.Ry` to the full reciprocal cutoff. The optional positive `CRPA.Dielectric.Cutoff.Ry` must not exceed it. A strictly smaller value is supported only for static reciprocal direct calculations, with zero real and imaginary frequencies. Omit the keyword or set it equal to the full reciprocal cutoff for full screening; do not use the keyword with Ewald.

## Symmetry and numerical convergence

Symmetry operations must be compatible with the reciprocal meshes, correlated subspace and reciprocal-column set. Inspect the operations and representative q points actually selected in the calculation log. The explicit covariant mode is suitable only for the supported symmetry and orbital conditions described in the input reference.

Converge the k/q meshes, Gamma-cell subdivision, KS band manifold, PAO basis, Coulomb cutoff, dielectric cutoff, radial interpolation and Fourier quadrature for each material. Compare the relevant complex tensor entries rather than only averaged U. The appropriate dielectric cutoff depends on the material, correlated subspace and required accuracy.

## Demonstrated scope

Static calculations have completed for cubic SrVO3 (three t2g CWFs), GaAs (eight s/p guides), and La2CuO4 (five Cu d guides). The demonstrated scope is nonmagnetic scalar periodic calculations with SOC off, uncontracted PAOs and real AO/Poly guides. Input support does not establish the numerical accuracy of other calculation modes.

The supplied SrVO3 light example ran successfully with an executable built from official OpenMX 4.0.1, using a 7³ main mesh, 28³ auxiliary mesh, 70 KS bands, three t2g CWFs, 5 Ry full-basis screening and four lattice translations. SCF converged, all 20 representative q points completed, and all 324 complex entries were finite. This example verifies ordinary operation, not convergence of physical interaction parameters. Reduced-cutoff screening has been exercised in the static material calculations; the light example uses full screening.

## References

See the [OpenMX manual](https://www.openmx-square.org/openmx_man4.0/) and its related-papers page for the electronic structure and CWF methods. Cite the relevant cRPA literature and the software using [CITATION.cff](../CITATION.cff).
