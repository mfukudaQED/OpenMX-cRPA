# Theory, computational method, and limitations

This document explains the native constrained random-phase approximation (cRPA) implemented in OpenMX-cRPA. It follows the calculation from the nonorthogonal pseudo-atomic orbital (PAO) basis to the four-index interaction tensor. All equations use Hartree atomic units unless indicated otherwise. The demonstrated production scope is described at the end. The [input reference](USAGE.md) specifies the available controls.

## Reading guide

The mathematical convention throughout is a lattice-normalized, **ordered PAO-product coefficient representation**. The Coulomb matrix is a bilinear form on those coefficients; the polarization is a coefficient matrix. Their product therefore needs no additional overlap inverse. This distinction is essential for a nonorthogonal and potentially redundant product basis. Sections 2–5 construct the electronic response; Sections 6–8 derive the interaction; Sections 9–11 describe the numerical cutoff, zone-center integration, and symmetry algorithms. The supported input combinations and output columns are specified separately in [Usage](USAGE.md).

| Symbol | Meaning | Shape / units |
|---|---|---|
| $`N_{\rm AO},N_b,N_w,N_p`$ | PAOs per cell, retained KS bands, CWFs, ordered PAO pairs | counts |
| $`N`$ | number of cells in a finite Born–von Karman normalization crystal | count |
| $`S,H,C`$ | PAO overlap, Hamiltonian and normalized KS coefficients | $`N_{\rm AO}\times N_{\rm AO}`$, $`N_{\rm AO}\times N_{\rm AO}`$, $`N_{\rm AO}\times N_b`$ |
| $`Q,T`$ | KS-to-CWF transformation and CWF coefficients in the PAO basis | $`N_b\times N_w`$, $`N_{\rm AO}\times N_w`$ |
| $`m_t,d_{ac}`$ | transition and target-density coefficient vectors | $`N_p`$, dimensionless |
| $`P_b^r`$ | constrained product-coefficient polarization | $`N_p\times N_p`$, Ha$`^{-1}`$ |
| $`v,W_b^r`$ | bare and partially screened product Coulomb matrices | $`N_p\times N_p`$, Ha |
| $`B`$ | Coulomb factor, $`v=BB^\dagger`$ | $`N_p\times r`$, Ha$`^{1/2}`$ |
| $`K,\epsilon_B`$ | response and dielectric in the factor space | $`r\times r`$, dimensionless |
| $`F,D`$ | target-pair coefficient and Coulomb-transformed target matrices | $`N_p\times N_w^2`$, $`r\times N_w^2`$ |

Here $`r`$ denotes the factor-space dimension; it is the number of selected reciprocal columns for direct reciprocal factors, or the retained factor rank for compressed factors. The position variable is written $`\mathbf r`$. The superscripts $`d,r`$ on polarization denote the target and residual screening, respectively.

## 1. Physical objective and conventions

Let $`v(\mathbf r,\mathbf r')=1/|\mathbf r-\mathbf r'|`$ be the bare Coulomb interaction and $`P`$ the independent-particle density response of the Kohn–Sham (KS) system. A low-energy model explicitly retains a chosen set of localized orbitals; screening processes assigned to this model should not also be included in its input interaction. The cRPA prescription separates $`P=P^d+P^r`$, where $`P^d`$ denotes the target contribution and $`P^r`$ the remaining polarization. The partial interaction obeys the Dyson equation

```math
W^r=v+vP^rW^r=(I-vP^r)^{-1}v.
```

Products here denote integration over intermediate spatial coordinates (or matrix multiplication in the appropriate representation). Full RPA uses $`P`$ rather than $`P^r`$. The distinction between full RPA and cRPA is the excluded polarization, not the bare Coulomb operator.

Let $`\mathbf a_i`$ and $`\mathbf b_i`$ be primitive direct and reciprocal vectors with $`\mathbf a_i\cdot\mathbf b_j=2\pi\delta_{ij}`$, and $`\Omega=|\mathbf a_1\cdot(\mathbf a_2\times\mathbf a_3)|`$ the primitive cell volume. A translation is $`\mathbf R=\sum_i R_i\mathbf a_i`$ with integer $`R_i`$. In formulas, momenta are Cartesian reciprocal vectors; in the input and internal fractional coordinates the phase $`\mathbf k\cdot\mathbf R`$ is $`2\pi\sum_i k_i R_i`$. We use $`N_k`$ equally weighted electronic momenta and $`N_q`$ main transfer momenta. The weights sum to one. The spin factor is two for the nonmagnetic scalar calculation considered here.

The time convention is $`e^{-i\omega t}`$. In atomic units $`z=\omega+i\eta`$ is an energy, with imaginary-axis arguments $`z=i\nu`$ and the strict static limit $`z=0`$. The response is to a perturbation in the electron's potential energy; a positive static potential repels electronic density, accounting for the negative static polarization. We take the occupations per spin, and explicitly include the spin degeneracy $`g_s=2`$. The program converts frequency inputs and interaction outputs between Ha and eV; the reciprocal cutoff in Ry uses $`1\ \mathrm{Ha}=2\ \mathrm{Ry}\simeq27.2114\ \mathrm{eV}`$.

To clarify the physical separation, denote the fully screened RPA interaction by $`W`$. Substitution of $`P=P^r+P^d`$ into its Dyson equation and multiplication by $`(I-vP^r)^{-1}`$ give

```math
W=W^r+W^r P^dW.
```

Thus the screening processes excluded by cRPA can, at the same independent-particle level and with identical spectra and basis conventions, be restored by a second screening step. This is the formal reason for excluding target-space screening before supplying an interaction to a model solver. It does not assert that an arbitrary interacting solver reproduces RPA.

## 2. Nonorthogonal PAOs and Kohn–Sham states

A PAO index $`\mu`$ specifies its site, radial function and real angular harmonic. The orbital in cell $`\mathbf R`$ is $`\phi_{\mu\mathbf R}(\mathbf r)=\phi_{\mu0}(\mathbf r-\mathbf R)`$, with the atomic position $`\boldsymbol\tau_\mu`$ already included in $`\phi_{\mu0}`$. In a Born–von Karman crystal with $`N`$ cells, use the lattice-phase Bloch convention

```math
|\phi_{\mu\mathbf k}\rangle=N^{-1/2}\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}|\phi_{\mu\mathbf R}\rangle.
```

The Hamiltonian and overlap matrix elements in this Bloch basis are

```math
H_{\mu\nu}(\mathbf k)=\langle\phi_{\mu\mathbf k}|\hat H|\phi_{\nu\mathbf k}\rangle
```

and

```math
S_{\mu\nu}(\mathbf k)=\langle\phi_{\mu\mathbf k}|\phi_{\nu\mathbf k}\rangle
```

respectively. Projecting

```math
\hat H|\psi_{n\mathbf k}\rangle=E_{n\mathbf k}|\psi_{n\mathbf k}\rangle
```

onto each PAO gives the generalized eigenproblem; normalizing the resulting KS states gives the metric normalization. The generalized eigenproblem and normalization are

```math
H(\mathbf k)C(\mathbf k)=S(\mathbf k)C(\mathbf k)E(\mathbf k),\qquad C^\dagger S C=I_{N_b},
```

```math
|\psi_{n\mathbf k}\rangle=\sum_{\mu=1}^{N_{\rm AO}}|\phi_{\mu\mathbf k}\rangle C_{\mu n}(\mathbf k).
```

The real-space matrix elements, for example

```math
H_{\mu\nu}(\mathbf R)=\langle\phi_{\mu0}|\hat H|\phi_{\nu\mathbf R}\rangle
```

yield the Bloch matrices

```math
H_{\mu\nu}(\mathbf k)=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}H_{\mu\nu}(\mathbf R),\qquad
S_{\mu\nu}(\mathbf k)=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}S_{\mu\nu}(\mathbf R).
```

The lattice translation phase follows directly from translational invariance of these real-space elements and the two normalized Bloch sums. The effective Hermitian matrices and metric used by OpenMX must be consistent with its eigenstates. The present scalar production implementation uses uncontracted PAOs.

Here $`C`$ is $`N_{\rm AO}\times N_b`$ and $`E`$ is the diagonal matrix of retained KS energies. The Euclidean normalization $`C^\dagger C=I`$ is generally incorrect for PAOs. The lattice-phase convention also means that no extra atomic-position phase is inserted into $`C`$ when building the PAO-pair vertices below. The number of retained KS bands determines the transition manifold and is an independent convergence parameter.

## 3. Closest Wannier functions and target weights

Let $`G(\mathbf k)`$ be the PAO coefficient matrix of $`N_w`$ localized guiding orbitals, and let $`h(E)`$ denote the energy-window weight used in the OpenMX closest Wannier function (CWF) construction. The weighted guide overlap in the orthonormal KS frame is

```math
A(\mathbf k)=h(E(\mathbf k))C^\dagger(\mathbf k)S(\mathbf k)G(\mathbf k).
```

For instance, an AO guide $`g_a`$ can be a real linear combination $`g_a=\sum_\mu G_{\mu a}\phi_{\mu0}`$ of orbitals on a site, including different radial functions with the same angular character. The corresponding overlap with a KS state is $`\sum_{\mu\nu}C_{\mu n}^*S_{\mu\nu}G_{\nu a}`$. This is why the PAO overlap appears in $`A`$. The guide vectors need not be mutually orthogonal, but their weighted projection must have full column rank.

For the demonstrated `Poly` window, write $`x=E-\mu_{\rm chem}`$, using the same energy unit for $`x`$ and the four window edges $`e_0<e_1\le e_2<e_3`$. The polynomial $`p(u)=1-6u^2+8u^3-3u^4`$ gives the documented OpenMX weight:

```math
h(E)=\begin{cases}
0 & x\le e_0,\\
p\big((e_1-x)/(e_1-e_0)\big) & e_0<x\le e_1,\\
1 & e_1<x\le e_2,\\
p\big((x-e_2)/(e_3-e_2)\big) & e_2<x\le e_3,\\
0 & x>e_3.
\end{cases}
```

The input `CWF.disentangling.Erange` specifies the edges in eV relative to the chemical potential; see the [OpenMX PAO guiding-function documentation](https://openmx-square.org/openmx_man4.0/s47_1_1_pao-guiding.html). This window is a guide-projection weight, **not** the Fermi occupation entering the polarization. The covariant path calls the upstream CWF window function rather than supplying a separate cRPA-specific polynomial.

The choice of guides and energy-window function is part of the physical definition of the model. For a full-column-rank projection $`A=X\Sigma Y^\dagger`$ (thin singular value decomposition), the semiunitary polar factor is

```math
Q=XY^\dagger=A(A^\dagger A)^{-1/2},\qquad Q^\dagger Q=I_{N_w}.
```

Indeed,

```math
\|A-Q\|_F^2=\mathrm{tr}(A^\dagger A)+N_w-2\mathrm{Re}\mathrm{tr}(Q^\dagger A)
```

For a thin SVD of $`A`$, the maximum of the real part of the last trace is

```math
\sum_a\Sigma_{aa}
```

attained by $`Q=XY^\dagger`$. This establishes the polar factor without a spread-minimization iteration.

A rank-deficient guide overlap does not uniquely determine this frame. The Bloch CWFs and their PAO coefficients are

```math
|\widetilde w_{a\mathbf k}\rangle=\sum_n|\psi_{n\mathbf k}\rangle Q_{na}(\mathbf k),\qquad T=CQ,\qquad T^\dagger S T=I_{N_w}.
```

The real-space CWFs on the main mesh are

```math
|w_{a\mathbf R}\rangle=N_k^{-1/2}\sum_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}|\widetilde w_{a\mathbf k}\rangle.
```

The one-body Hamiltonian projected into this same target frame is $`Q^\dagger E Q`$. The ordinary native path captures the CWF transformation from OpenMX rather than introducing a second Wannier localization algorithm. Explicit covariant mode reconstructs the same type of polar factor from the symmetry-averaged electronic data (Section 11). See the [OpenMX manual](https://www.openmx-square.org/openmx_man4.0/) for the CWF window and guide settings.

The corresponding physical projector is

```math
\hat\Pi_d=\sum_a|\widetilde w_{a\mathbf k}\rangle\langle\widetilde w_{a\mathbf k}|
```

In nonorthogonal PAO coefficient space it acts as the map $`TT^\dagger S`$. It is idempotent because $`T^\dagger ST=I`$. Its Hermiticity is with respect to the PAO metric, not necessarily the Euclidean inner product. Transforming to the orthonormal KS frame yields $`C^\dagger STT^\dagger SC=QQ^\dagger`$.

In the KS basis, the target projector is $`\Pi_d=QQ^\dagger`$. The band-resolved target weight is

```math
p_{n\mathbf k}=\langle\psi_{n\mathbf k}|\hat\Pi_d|\psi_{n\mathbf k}\rangle=\sum_a|[C^\dagger S T]_{na}|^2=\sum_a|Q_{na}|^2.
```

Thus $`0\le p_{n\mathbf k}\le1`$. For a target composed of isolated KS eigenstates the weights are zero or one; entangled states generally have fractional weights. The last equality assumes the CWFs lie in the retained KS span. The overlap-based expression is the one evaluated by [`CRPA_TargetWeights`](../native/src/CRPA_CWF.c). It is essential not to replace $`C^\dagger S T`$ by $`C^\dagger T`$.

## 4. Localized product representation of transition densities

### 4.1 Finite-range products

PAOs have compact radial support. For a pair $`I=(\mu,\nu,\mathbf R_I)`$ define

```math
b_I(\mathbf r)=\phi_{\mu0}^*(\mathbf r)\phi_{\nu\mathbf R_I}(\mathbf r),\qquad b_{I\mathbf q}(\mathbf r)=\sum_{\mathbf L}e^{i\mathbf q\cdot\mathbf L}b_I(\mathbf r-\mathbf L).
```

Pairs whose support spheres are disjoint vanish and need not be enumerated. Let $`N_p`$ be the number of retained pairs. The pair functions need not be linearly independent. The native code uses ordered pairs and retains their lattice translations; it does not assume that products on different cells are interchangeable without a phase.

### 4.2 Expansion of the transition vertex

The transfer $`\mathbf q`$ connects $`\mathbf k`$ to $`\mathbf k'=\mathbf k+\mathbf q`$, folded consistently into the electronic mesh. Expand the transition density

```math
\rho_t(\mathbf r)=\psi_{n\mathbf k}^*(\mathbf r)\psi_{m\mathbf k'}(\mathbf r)
```

using the two PAO Bloch sums:

```math
\rho_t(\mathbf r)=\frac1N\sum_{\mu\nu}\sum_{\mathbf L,\mathbf L'}
C_{\mu n}^*(\mathbf k)C_{\nu m}(\mathbf k')
e^{-i\mathbf k\cdot\mathbf L+i\mathbf k'\cdot\mathbf L'}
\phi_{\mu\mathbf L}^*(\mathbf r)\phi_{\nu\mathbf L'}(\mathbf r).
```

Set $`\mathbf L'=\mathbf L+\mathbf R_I`$. Then

```math
\phi_{\mu\mathbf L}^*\phi_{\nu,\mathbf L+\mathbf R_I}=b_I(\mathbf r-\mathbf L)
```

The combined phase is

```math
e^{-i\mathbf k\cdot\mathbf L}e^{i\mathbf k'\cdot(\mathbf L+\mathbf R_I)}=e^{i\mathbf q\cdot\mathbf L}e^{i\mathbf k'\cdot\mathbf R_I}.
```

Consequently,

```math
m^I_{nm}(\mathbf k,\mathbf q)=C_{\mu n}^*(\mathbf k)C_{\nu m}(\mathbf k')e^{i\mathbf k'\cdot\mathbf R_I},\qquad \psi_{n\mathbf k}^*\psi_{m\mathbf k'}=N^{-1}\sum_I b_{I\mathbf q}m^I_{nm}.
```

The $`N^{-1}`$ factor follows from the two normalized Bloch sums; in the lattice-normalized polarization below the crystal-volume factors have been collected into the momentum weights and the Coulomb metric. The vector $`m`$ is a coefficient vector of dimension $`N_p`$, not an overlap projection onto the pair basis. Therefore no inverse of the pair overlap matrix is required. See [`CRPA_Vertex`](../native/src/CRPA_Pair.c).

### 4.3 Ordered pairs, charge, and the product metric

The exact reverse-pair relation for $`\bar I=(\nu,\mu,-\mathbf R_I)`$ is $`b_I^*(\mathbf r)=b_{\bar I}(\mathbf r-\mathbf R_I)`$ and hence

```math
b_{I\mathbf q}^*(\mathbf r)=e^{i\mathbf q\cdot\mathbf R_I}b_{\bar I,-\mathbf q}(\mathbf r).
```

Thus exchange of the ordered PAOs entails both a transfer reversal and a phase. Restricting to unordered pairs and multiplying by two is not generally correct.

The integrated local product charge is $`Q_I^{\rm ch}=\int d^3r\,b_I(\mathbf r)=S_{\mu\nu}(\mathbf R_I)`$ when the integral and the overlap use identical PAOs and exact integration. At zero transfer the charge contraction is

```math
\sum_I Q_I^{\rm ch}m^I_{nm}(\mathbf k,0)=[C^\dagger S C]_{nm}=\delta_{nm}.
```

Finite quadrature and the effective SCF metric can introduce differences between independently evaluated integrals and this identity; it is a consistency relation, not a prescription to silently rescale charges.

Define the product overlap

```math
O_{IJ}(\mathbf q)=\int_\Omega b_{I\mathbf q}^*b_{J\mathbf q}\,d^3r
```

It is positive semidefinite with units bohr$`^{-3}`$ and can be singular because the products are redundant. A projection of $`\sum_J b_{J\mathbf q}m^J`$ onto these functions would give $`Om`$, not $`m`$. The actual coefficients are obtained algebraically from the KS coefficients; they are not obtained by projecting a density and then inverting $`O`$. In a genuine auxiliary-basis fit with functions $`\beta_A`$, the coefficient map would instead involve $`(O^\beta)^+T^\beta`$, with $`O^\beta_{AB}=\langle\beta_A|\beta_B\rangle`$ and $`T^\beta_{AI}=\langle\beta_A|b_{I\mathbf q}\rangle`$. No such fit is required here.

## 5. Independent-particle response and weighted cRPA

Define the common Fermi function and its derivative by

```math
f(E)=\frac{1}{1+\exp[(E-\mu_{\rm chem})/(k_BT)]},\qquad f'(E)=-\frac{f(E)[1-f(E)]}{k_BT}.
```

Here $`\mu_{\rm chem}`$ is the chemical potential, distinct from the PAO index $`\mu`$. Let $`z=\omega+i\eta`$ with $`\eta\ge0`$ denote a complex energy argument (the input frequency components are specified in eV). For transition $`t=(\mathbf k,n,m)`$ define

```math
\Delta E_t=E_{n\mathbf k}-E_{m\mathbf k'},\quad \Delta f_t=f(E_{n\mathbf k})-f(E_{m\mathbf k'}),\quad a_t(z)=2w_{\mathbf k}\frac{\Delta f_t}{z+\Delta E_t}.
```

The spectral form of the independent-particle response follows from the linear response of the one-particle density matrix. In the KS eigenbasis the retarded response of an occupied-state density matrix to a perturbing one-body potential has the occupation difference divided by the complex excitation energy. With the transition-density orientation chosen in Section 4, the real-space density response in a finite crystal is

```math
\chi(\mathbf r,\mathbf r';z)=g_s\sum_{\mathbf k,\mathbf q}\sum_{nm}
\frac{f_{n\mathbf k}-f_{m,\mathbf k+\mathbf q}}{z+E_{n\mathbf k}-E_{m,\mathbf k+\mathbf q}}
\rho_t(\mathbf r)\rho_t^*(\mathbf r').
```

This is the independent-particle spectral sum in the adopted momentum convention. No additional spin sum is made for the nonmagnetic scalar bands. For completeness, the origin of the normalization can be seen from this finite-crystal expression. Each normalized transition density is $`N^{-1}`$ times the Bloch product expansion of Section 4. Each product of two transition densities in the spectral sum thus carries $`N^{-2}`$. In the uniform finite crystal the electronic momentum sum has $`N`$ points and the decomposition of the translation-invariant response kernel into its $`N`$ transfer sectors has an outer $`1/N`$. The remaining transfer-resolved kernel on one cell is

```math
\chi_{\mathbf q}^r(\mathbf r,\mathbf r';z)=\sum_{IJ}b_{I\mathbf q}(\mathbf r)[P_b^r(\mathbf q,z)]_{IJ}b_{J\mathbf q}^*(\mathbf r').
```

In particular the coefficient matrix contains a normalized electronic sum $`w_{\mathbf k}=1/N_k`$, not $`1/(\Omega N_k)`$. The cell volume instead enters the Coulomb lattice integral. The distinction between a finite normalization crystal and the discrete meshes used to approximate Brillouin-zone integrals is important: the auxiliary electronic mesh changes the quadrature, not the normalization of the final interaction.

The $`n,m`$ sum includes both transition directions; a second factor of two must not be inserted. The independent-particle response in pair-coefficient space is

```math
P_b(\mathbf q,z)=\sum_t a_t(z)m_t m_t^\dagger.
```

In weighted cRPA, the scalar target-transition fraction is $`\alpha_t=p_{n\mathbf k}p_{m\mathbf k'}`$. Therefore

```math
P_b^d=\sum_t a_t\alpha_t m_t m_t^\dagger,\qquad P_b^r=P_b-P_b^d=\sum_t a_t(1-\alpha_t)m_t m_t^\dagger.
```

This directly removes all target-to-target transitions in the isolated-band limit and removes a fractional contribution for hybridized bands. A transition with only one target-like endpoint is not automatically removed. Full RPA corresponds to setting $`\alpha_t=0`$, i.e. using $`a_t`$ instead of $`a_t(1-\alpha_t)`$. Scalar weighted cRPA is not generally the polarization of the projected one-body Hamiltonian $`Q^\dagger E Q`$, nor a coherent projection of both transition vertices. These are different downfolding prescriptions.

### 5.1 Static finite-temperature limit

For $`z=0`$ the quotient $`\Delta f/\Delta E`$ is nonpositive. At coincident energies it is defined by the continuous limit $`f'(E)`$, not by discarding the transition. For nearby energies the exact identity

```math
\frac{f(E_1)-f(E_2)}{E_1-E_2}=-\sqrt{[-f'(E_1)][-f'(E_2)]}\,\mathrm{sinhc}\!\left(\frac{E_1-E_2}{2k_BT}\right),\qquad \mathrm{sinhc}(x)=\frac{\sinh x}{x},\quad \mathrm{sinhc}(0)=1
```

avoids subtracting nearly equal occupations. This follows by writing $`f(E)=\tfrac12[1-\tanh((E-\mu_{\rm chem})/(2k_BT))]`$ and using the difference identity for hyperbolic tangents. The production weight routine also uses hole occupations to avoid loss of precision near full occupation. For $`z\ne0`$, an exactly degenerate transition with equal occupations has zero numerator, unlike its strict static limit. The zero-temperature, zero-frequency and zero-transfer limits need not commute. Static $`z=0`$ must not be confused with a finite real-axis broadening at nominal zero frequency. See [`CRPA_TransitionWeight`](../native/src/CRPA_Polarization.c).

At zero temperature, the derivative tends to a distribution concentrated at the Fermi surface. A finite-temperature mesh sum should not be presented as a zero-temperature tetrahedron integration. The native production method documented here is finite temperature; convergence toward a metallic zero-temperature response requires a separate study of mesh and temperature. For insulators, the charge vertex for interband transitions vanishes at zero transfer and is generally linear in small $`q`$ for smooth states. The metallic static intraband term can instead produce a finite compressibility contribution. Weighted cRPA modifies these contributions according to the retained transition fraction, so the full RPA long-wavelength response cannot simply be substituted for the constrained one.

## 6. Periodic Coulomb metric

Begin with the real-space lattice Coulomb matrix

```math
v_{IJ}(\mathbf L)=\iint d^3r\,d^3r'\,b_I^*(\mathbf r)\frac{b_J(\mathbf r'-\mathbf L)}{|\mathbf r-\mathbf r'|},\qquad
v_{IJ}(\mathbf q)=\sum_{\mathbf L}e^{i\mathbf q\cdot\mathbf L}v_{IJ}(\mathbf L).
```

Although the products have compact support, their Coulomb interaction does not. Truncating the lattice sum at the PAO support radius would omit the long-range interaction. The periodic Green function at finite transfer is

```math
G_{\mathbf q}(\mathbf r,\mathbf r')=\frac{1}{\Omega}\sum_{\mathbf G}\frac{4\pi}{|\mathbf q+\mathbf G|^2}e^{i(\mathbf q+\mathbf G)\cdot(\mathbf r-\mathbf r')}.
```

Integrating this kernel between $`b_{I\mathbf q}`$ and $`b_{J\mathbf q}`$ on a cell gives the same Coulomb matrix as the lattice sum, subject to consistent boundary conditions and convergence. Because the cell integral of $`b_{I\mathbf q}^*e^{i\mathbf K\cdot\mathbf r}`$ equals the complex conjugate of its local Fourier integral, the two matrix elements each supply one local form factor. This yields the single $`1/\Omega`$ prefactor in the following reciprocal expression.

At a nonsingular transfer $`\mathbf q`$ define $`\mathbf K=\mathbf q+\mathbf G`$, with $`\mathbf G`$ a reciprocal lattice vector. The product form factor is

```math
F_I^{\rm AO}(\mathbf K)=\int_{\mathbb R^3} b_I(\mathbf r)e^{-i\mathbf K\cdot\mathbf r}\,d^3r.
```

The Fourier expansion of the Bloch product is

```math
b_{I\mathbf q}(\mathbf r)=\Omega^{-1}\sum_{\mathbf G}F_I^{\rm AO}(\mathbf K)e^{i\mathbf K\cdot\mathbf r}
```

Inserting this expansion into the Coulomb integral of two products gives

```math
v_{IJ}(\mathbf q)=\frac{4\pi}{\Omega}\sum_{\mathbf G}\frac{[F_I^{\rm AO}(\mathbf K)]^*F_J^{\rm AO}(\mathbf K)}{|\mathbf K|^2}.
```

The factor $`4\pi/|\mathbf K|^2`$ is the Fourier transform of $`1/r`$. This expression is a Gram matrix and is positive semidefinite. Equivalently, it is the lattice Fourier transform of Coulomb integrals between $`b_I`$ and translated $`b_J`$. Its units are Hartree. In the reciprocal method the sum is restricted by $`|\mathbf K|^2/2\le E_C`$ when $`E_C`$ is in Hartree, or $`|\mathbf K|^2\le E_C`$ when the numerical cutoff is expressed in Ry and momenta in bohr$`^{-1}`$.

### 6.1 Evaluation of PAO-product Fourier integrals

Choose a center $`\mathbf c_I`$ and a support sphere containing the nonzero product. Expand the product about that center in normalized real spherical harmonics $`Y_{lm}`$:

```math
b_I(\mathbf c_I+r\hat{\mathbf u})=\sum_{lm}b_{I,lm}(r)Y_{lm}(\hat{\mathbf u}),\qquad b_{I,lm}(r)=\int d\hat{\mathbf u}\,Y_{lm}(\hat{\mathbf u})b_I(\mathbf c_I+r\hat{\mathbf u}).
```

Using the plane-wave expansion gives

```math
F_I^{\rm AO}(\mathbf K)=4\pi e^{-i\mathbf K\cdot\mathbf c_I}\sum_{lm}(-i)^lY_{lm}(\hat{\mathbf K})\int_0^{r_I}r^2 b_{I,lm}(r)j_l(Kr)\,dr.
```

Here $`j_l`$ is the spherical Bessel function, $`K=|\mathbf K|`$, and $`r_I`$ encloses the support. For real PAOs the angular coefficients are real. Truncation at `CRPA.Coulomb.Fourier.Lmax`, radial/angular quadrature and interpolation in $`K`$ are independent numerical approximations. This evaluates the Fourier transform of the **product**, not a product of two separately truncated KS plane-wave expansions. The implementation can reuse equivalent local products and momentum-independent transform tables. The Ewald alternative separates short-range and smooth periodic contributions; its settings differ from the reciprocal cutoff route. The static reciprocal direct route is the documented material-calculation path.

The real-harmonic convention in the reciprocal evaluator uses normalized associated Legendre functions without the Condon–Shortley phase, cosine components for positive magnetic index and sine components for negative index. The projection uses radial quadrature, Gauss–Legendre polar nodes and azimuthal quadrature. The radial integrals are tabulated on a uniform $`K`$ grid with spacing controlled by `CRPA.Coulomb.Fourier.DK`, and evaluated by four-point Lagrange interpolation where applicable. At $`K=0`$ the spherical Bessel limits are $`j_0(0)=1`$, $`j_{l>0}(0)=0`$. In the covariant path equivalent shell-pair geometries are treated in a local axial frame, with the two AO rotations and the multipole rotation restoring the original orientation. Finite $`L_{\max}`$ and quadrature remain approximations even when symmetry is preserved.

### 6.2 Alternative Ewald representation

The Ewald separation uses a positive inverse-length parameter $`\eta_E`$ distinct from the frequency broadening:

```math
\frac1r=\frac{\mathrm{erfc}(\eta_E r)}r+\frac{\mathrm{erf}(\eta_E r)}r.
```

The short-range term is evaluated using localized integrals and a real-space lattice sum. The smooth term has the reciprocal representation

```math
v_{IJ}^{\rm LR}(\mathbf q)=\frac{4\pi}{\Omega}\sum_{\mathbf G}\frac{e^{-|\mathbf q+\mathbf G|^2/(4\eta_E^2)}}{|\mathbf q+\mathbf G|^2}[F_I^{\rm AO}(\mathbf q+\mathbf G)]^*F_J^{\rm AO}(\mathbf q+\mathbf G).
```

The separation is exact in the infinite-cutoff limit when both pieces are evaluated consistently. Finite Ewald real- and reciprocal-space cutoffs require independent convergence. At the exact origin, removing the constant mode also entails the zero-average convention for the short-range contribution. This alternative is not the same finite-cutoff approximation as the reciprocal direct route. The material benchmarks described below use the latter; see [Usage](USAGE.md) for Ewald settings.

### 6.3 Relation to a plane-wave response representation

This is an algebraic comparison, not an additional plane-wave calculation required by the program. For a common reciprocal set define $`Z_{GI}=F_I^{\rm AO}(\mathbf q+\mathbf G)/\sqrt\Omega`$ and $`v_G=\mathrm{diag}(4\pi/|\mathbf q+\mathbf G|^2)`$. Then $`v=Z^\dagger v_G Z`$. A plane-wave coefficient representation of the same response would have $`P_G^r=ZP_b^rZ^\dagger`$. Multiplying its Dyson equation $`W_G^r=v_G+v_G P_G^rW_G^r`$ on the left by $`Z^\dagger`$ and on the right by $`Z`$ gives

```math
Z^\dagger W_G^r Z=v+vP_b^r(Z^\dagger W_G^r Z).
```

Thus the contraction is precisely $`W_b^r`$ when the two representations use the same transition densities, weights, reciprocal components and momentum integration. No inverse of $`Z`$ is required. This explains why the method can form the Coulomb-weighted transition vertices directly from local products, without exporting or constructing separate plane-wave expansions of KS wavefunctions. It does **not** imply numerical equivalence to a method that first truncates each KS wavefunction in a plane-wave basis or uses a different exclusion rule.

## 7. Coulomb-factor representation and screening

The product-space Dyson equation can be derived without treating the products as an orthonormal basis. Let $`\mathcal B`$ denote the map from a coefficient vector to the physical density $`\sum_I b_{I\mathbf q}m^I`$, and let $`V`$ denote the bare Coulomb operator. Then $`\chi^r=\mathcal B P_b^r\mathcal B^\dagger`$ and $`v=\mathcal B^\dagger V\mathcal B`$. The projected screened operator is $`W_b^r=\mathcal B^\dagger W^r\mathcal B`$. Multiplying the operator equation $`W^r=V+V\chi^r W^r`$ by these maps gives

```math
W_b^r=v+vP_b^rW_b^r.
```

There is no $`O^{-1}`$ here: $`P_b^r`$ is a coefficient matrix and $`v,W_b^r`$ are bilinear matrices. Inserting a product overlap inverse would change the response, not correct its normalization.

Let $`B`$ be a matrix with $`N_p`$ rows such that $`v=BB^\dagger`$ (within the selected Coulomb approximation). For direct reciprocal factors, label columns by $`\mathbf G`$ and choose

```math
B_{I\mathbf G}=\sqrt{\frac{4\pi}{\Omega|\mathbf K|^2}}[F_I^{\rm AO}(\mathbf K)]^*.
```

Thus $`B`$ has units of square root of Hartree and reproduces the Coulomb matrix of Section 6. Its number of columns is the number of selected reciprocal channels, unless a compressed factor is used. The residual polarization $`P_b^r`$ has units of inverse Hartree.

Substituting $`v=BB^\dagger`$ into $`W_b^r=v+vP_b^rW_b^r`$ and setting $`W_b^r=BX B^\dagger`$ gives a solution if

```math
X=I+KX,\qquad K=B^\dagger P_b^r B.
```

Therefore, with a nonsingular dielectric matrix,

```math
W_b^r=B(I-K)^{-1}B^\dagger,\qquad K=\sum_t a_t(1-\alpha_t)\widehat m_t\widehat m_t^\dagger,\quad \widehat m_t=B^\dagger m_t.
```

This derivation does not require $`B`$ to be square or $`v`$ to be invertible. The dimensionless matrix $`\epsilon_B=I-K`$ is the Coulomb-factor dielectric matrix. In the static limit all residual transition weights are nonpositive, so $`K`$ is negative semidefinite and $`\epsilon_B`$ positive definite in exact arithmetic. The static response can be accumulated using a Hermitian rank-$`k`$ Gram update with columns $`\sqrt{-a_t(1-\alpha_t)}\widehat m_t`$. General complex-frequency response requires complex weighted products rather than this real-weight square-root construction. The linear systems are solved for the required target vectors; constructing an explicit inverse or the full screened pair matrix is not necessary.

The static ordering in the positive-semidefinite sense is $`0\preceq W_b\preceq W_b^r\preceq v`$ for exact common factors, nonnegative transition-exclusion fractions and strictly static weights. This follows from $`K\preceq0`$, $`K_{\rm RPA}\preceq K_{\rm cRPA}`$ and the order-reversing property of positive-definite matrix inversion. It constrains quadratic forms, not the sign or ordering of every off-diagonal four-index matrix element. General complex-frequency matrices do not have this static ordering.

### 7.1 Optional Coulomb-metric compression

A pivoted Cholesky approximation replaces $`v`$ by $`LL^\dagger`$. Starting from residual $`R^{(0)}=v`$, at step $`j`$ choose the largest residual diagonal $`p`$ and append

```math
\ell=R^{(j)}_{:p}/\sqrt{R^{(j)}_{pp}},\qquad R^{(j+1)}=R^{(j)}-\ell\ell^\dagger.
```

Only the diagonal and selected Coulomb columns need be evaluated. A positive semidefinite residual obeys $`\|R\|_2\le\mathrm{tr}R`$; a trace tolerance controls the omitted metric, but does not by itself guarantee convergence of every screened tensor entry. Using $`B=L`$ in the equations above gives the compressed interaction. This is distinct from the direct reciprocal factor and from a reduction of the dielectric energy cutoff. Consult [Usage](USAGE.md) for the supported combinations of `CRPA.Coulomb.Factor` and cutoff controls.

## 8. CWF density products and the output tensor

Starting from the normalized Bloch CWFs, insert the PAO Bloch sums into their inverse Fourier transform. Define the real-space PAO coefficient

```math
L_{\mu a}(\mathbf T)=N_k^{-1}\sum_{\mathbf k} e^{i\mathbf k\cdot\mathbf T}T_{\mu a}(\mathbf k)
```

Then one obtains

```math
w_{a\mathbf R_0}(\mathbf r)=\sum_{\mu\mathbf T}L_{\mu a}(\mathbf T-\mathbf R_0)\phi_{\mu\mathbf T}(\mathbf r).
```

For a uniform finite mesh this is a periodic Wannier expansion. The ordered product coefficients in real space are $`L_{\mu a}^*(\mathbf T)L_{\nu c}(\mathbf T+\mathbf R_I)`$. Fourier transformation with $`e^{-i\mathbf q\cdot\mathbf T}`$ and discrete momentum orthogonality select the right momentum $`\mathbf k+\mathbf q`$, giving the following form factor.

The CWF density-pair form factors are calculated with the same pair basis as the KS vertices. For the product $`\rho_{ac,0}(\mathbf r)=w_{a0}^*(\mathbf r)w_{c0}(\mathbf r)`$ define

```math
d^I_{ac}(\mathbf q)=\sum_{\mathbf k}w_{\mathbf k}T_{\mu a}^*(\mathbf k)T_{\nu c}(\mathbf k+\mathbf q)e^{i(\mathbf k+\mathbf q)\cdot\mathbf R_I}.
```

This expression follows by inserting the CWF Fourier sums and collecting the terms with fixed momentum transfer $`\mathbf q`$. It is evaluated on the electronic mesh used for the respective transfer. Let $`F`$ be the $`N_p\times N_w^2`$ matrix of these target coefficient vectors and $`D=B^\dagger F`$. To avoid confusion, $`F`$ here is a matrix of CWF-pair **coefficients**, whereas $`F_I^{\rm AO}`$ in Section 6 is an AO-product Fourier integral. See [`CRPA_FormFactor`](../native/src/CRPA_Pair.c).

For a fixed transfer the bare and screened pair contractions are

```math
\mathcal V(\mathbf q)=D^\dagger D,\qquad \mathcal W^r(\mathbf q,z)=D^\dagger(I-K)^{-1}D.
```

The latter can be calculated by solving $`(I-K)Y=D`$ and then multiplying by $`D^\dagger`$. The left vector is conjugated by this matrix contraction. The file uses the two-electron integral index convention

```math
U_{abcd}(\mathbf R,z)=\iint w_{a0}^*(\mathbf r)w_{b\mathbf R}^*(\mathbf r')W^r(\mathbf r,\mathbf r';z)w_{c0}(\mathbf r)w_{d\mathbf R}(\mathbf r')\,d^3r\,d^3r'.
```

With the above Fourier convention it is obtained as

```math
U_{abcd}(\mathbf R,z)=\sum_{\mathbf q}w_{\mathbf q}e^{-i\mathbf q\cdot\mathbf R}\,d_{ca}(\mathbf q)^\dagger W_b^r(\mathbf q,z)d_{bd}(\mathbf q).
```

More explicitly, translating the second density by $`\mathbf R`$ multiplies its Fourier coefficient by $`e^{-i\mathbf q\cdot\mathbf R}`$. The Fourier coefficient of the complex conjugate of the first density is represented by the pair with reversed orbital indices, $`d_{ca}`$. The bilinear Coulomb form then contracts this vector on the left with a Hermitian transpose. The normalized transfer sum supplies the final factor $`w_{\mathbf q}`$; no additional cell-volume factor occurs.

In the native pair-matrix column ordering, a pair $`(a,c)`$ occupies index $`a+N_wc`$ in zero-based notation. The output element $`(a,b,c,d)`$ is read from row $`(c,a)`$ and column $`(b,d)`$, i.e. linear column-major index $`c+N_wa+N_w^2(b+N_wd)`$. The file converts orbital labels to one-based indexing.

The conjugated left density explains the reversed pair $`(c,a)`$. The same expression with $`v`$ gives the bare tensor. A conventional density-pair notation $`\mathcal U_{ac,bd}`$ denotes this same integral; it must not be confused with the order of the four output columns.

| Quantity | File indices |
|---|---|
| Intraorbital $`U_a`$ | $`U_{aaaa}(0,z)`$ |
| Interorbital direct $`U'_{ab}`$ | $`U_{abab}(0,z)`$, $`a\ne b`$ |
| Exchange $`J_{ab}`$ | $`U_{abba}(0,z)`$, $`a\ne b`$ |
| Intercell direct $`V_{ab}(\mathbf R)`$ | $`U_{abab}(\mathbf R,z)`$, $`\mathbf R\ne0`$ |

For multiple atoms in the primitive cell, $`\mathbf R=0`$ means intracell, not necessarily the same atomic site. Do not average together different sites or neighbor shells without defining the convention. The code stores all $`N_w^4`$ complex elements per translation and frequency, in Ha and eV, with one-based orbital indices. Guide centers in the file are not necessarily CWF charge centroids. The tensor can be used in a static two-body Hamiltonian when the static approximation is appropriate; dynamic interactions instead depend on the frequency transferred between density operators. See [`CRPA_Production.c`](../native/src/CRPA_Production.c) and [Usage](USAGE.md).

A static model with these conventions has a two-body term

```math
\hat H_{\rm int}=\frac12\sum_{\mathbf T,\mathbf R}\sum_{abcd,\sigma\sigma'}
 U_{abcd}(\mathbf R,0)
 \hat c^\dagger_{a\mathbf T\sigma}\hat c^\dagger_{b,\mathbf T+\mathbf R,\sigma'}
 \hat c_{d,\mathbf T+\mathbf R,\sigma'}\hat c_{c\mathbf T\sigma},
```

where $`\hat c^\dagger`$ and $`\hat c`$ create and annihilate electrons in the same CWF basis. This is the subset with two orbitals in each of two cells. A nonzero-cell $`U_{abba}(\mathbf R)`$ is not the conventional intercell exchange between $`w_{a0}`$ and $`w_{b\mathbf R}`$: the latter requires cross-cell density products on each spatial argument. Nor does this output enumerate every possible four-independent-cell integral. Onsite exchange in the table is valid for the indicated intracell orbitals.

## 9. Separate dielectric and Coulomb cutoffs

Let $`E_C`$ be the full reciprocal cutoff and $`E_D\le E_C`$ the dielectric cutoff. Partition the direct Coulomb columns as $`B=(B_L,B_H)`$, with low channels inside $`E_D`$ and the remaining high channels between $`E_D`$ and $`E_C`$. Consequently $`v=B_LB_L^\dagger+B_HB_H^\dagger`$. The full projected interaction can be written

```math
\mathcal W^r=D^\dagger D+D^\dagger[(I-K)^{-1}-I]D.
```

The first term is the bare interaction; the second is the screening correction. Retain the complete bare term but evaluate the correction only in the low-reciprocal subspace:

```math
\mathcal W^r_{E_C,E_D}=D^\dagger D+D_L^\dagger[(I_L-K_{LL})^{-1}-I_L]D_L,\qquad D_L=B_L^\dagger F,\quad K_{LL}=B_L^\dagger P_b^r B_L.
```

This reduces to full screening at $`E_D=E_C`$. If $`P_b^r=0`$, the result is the full bare interaction independently of $`E_D`$. In contrast, simply lowering $`E_C`$ removes high-reciprocal contributions from the bare interaction as well.

Equivalently, the implementation evaluates

```math
\mathcal V=D_L^\dagger D_L+D_H^\dagger D_H,\qquad
\mathcal W^r_{E_C,E_D}=D_L^\dagger(I_L-K_{LL})^{-1}D_L+D_H^\dagger D_H.
```

The high-component bare contribution can be accumulated in reciprocal-column tiles: $`D_H^\dagger D_H=\sum_j D_{H_j}^\dagger D_{H_j}`$. This requires neither storing the full high-component factor nor forming its polarization matrix. The low/high partition is performed on the Cartesian kinetic-energy criterion before symmetry-adapted basis changes, so accepted symmetry operations must preserve both sets.

The approximation is not exact elimination of the high channels. When the indicated inverses exist, the low-low block of the full dielectric inverse is

```math
[(I-K)^{-1}]_{LL}=[I_L-K_{LL}-K_{LH}(I_H-K_{HH})^{-1}K_{HL}]^{-1}.
```

The reduced-cutoff algorithm omits the Schur-complement term and screening corrections involving $`D_H`$. The omitted terms describe coupling to high reciprocal channels (local-field effects). Preserving the bare interaction therefore provides no guarantee of convergence of the screened interaction. Compare full complex tensor entries against increasing dielectric cutoffs, keeping the full Coulomb cutoff fixed.

For a static Hermitian dielectric matrix write $`\epsilon_B=\begin{pmatrix}A&C^\dagger\\ C&H\end{pmatrix}`$, with $`A=I_L-K_{LL}`$, $`C=-K_{HL}`$ and $`H=I_H-K_{HH}`$. Its exact inverse contraction can also be obtained by block elimination:

```math
D^\dagger\epsilon_B^{-1}D=D_L^\dagger A^{-1}D_L+(D_H-CA^{-1}D_L)^\dagger(H-CA^{-1}C^\dagger)^{-1}(D_H-CA^{-1}D_L).
```

The reduced scheme replaces the second term by $`D_H^\dagger D_H`$. Their difference does not have a general definite sign; monotonic convergence of each tensor entry with the dielectric cutoff is not guaranteed. These equations explain why convergence must be assessed for the screened interaction itself.

Set `CRPA.Coulomb.Cutoff.Ry` to $`E_C`$. The optional positive `CRPA.Dielectric.Cutoff.Ry` must not exceed it. A strictly smaller value is supported only for static reciprocal direct calculations with both frequency components zero. Omit the keyword or set it equal to $`E_C`$ for full screening. Do not use it with Ewald.

## 10. Long-wavelength Coulomb singularity and Gamma-cell integration

The $`\mathbf G=0`$ term has a $`1/q^2`$ singularity as $`q\to0`$; its numerator is governed by the pair charges $`F_I^{\rm AO}(0)=\int b_I(\mathbf r)d^3r`$. At exactly $`\mathbf q=0`$, removing the constant Fourier component defines a zero-average periodic Coulomb kernel. However, the single point is not equivalent to the entire finite-volume cell around Gamma: the three-dimensional Coulomb singularity is integrable, and a finite contribution from this cell remains. A screened-cell average must include the momentum dependence of the polarization and the dielectric inversion.

The singular term is explicitly

```math
4\pi F_I^{\rm AO}(\mathbf q)^*F_J^{\rm AO}(\mathbf q)/(\Omega q^2)
```

It is rank one in the ordered-pair space. The remaining reciprocal vectors form the regular body near Gamma. The continuum contribution of the central cell $`\mathcal C_\Gamma`$ to the interaction tensor has the normalization

```math
\frac1{\Omega_{\rm BZ}}\int_{\mathcal C_\Gamma}d^3q\, e^{-i\mathbf q\cdot\mathbf R}\,d_{ca}(\mathbf q)^\dagger W_b^r(\mathbf q,z)d_{bd}(\mathbf q),\qquad \Omega_{\rm BZ}=\frac{(2\pi)^3}{\Omega}.
```

The weight of this cell in the main tensor grid is $`1/N_q`$. Its direction-dependent screening is determined from the actual electronic transition weights at each nonzero transfer, rather than a prescribed scalar dielectric constant.

The Gamma-cell midpoint scheme divides the main central reciprocal cell along axis $`i`$ into an even number $`s_i`$ of intervals. If $`N_i`$ is the main q-grid size along that axis, the midpoint coordinates in fractional reciprocal units are

```math
q_i^{(j_i)}=\frac{2j_i+1-s_i}{2N_i s_i},\qquad j_i=0,\ldots,s_i-1.
```

These nodes avoid the origin. For a main electronic grid $`K_i`$ the auxiliary electronic size is $`K_i^{\rm aux}=\mathrm{lcm}(K_i,2N_i s_i)`$, ensuring that every midpoint shift is an integer number of auxiliary mesh steps. Each noncentral main q point has weight $`1/N_q`$; each central-cell midpoint has weight $`1/(N_qs_1s_2s_3)`$. The total weight remains one. The main and auxiliary KS and CWF states use consistent converged electronic structure, chemical potential, temperature, guiding orbitals and gauge conventions (or the same explicitly covariant construction). The auxiliary mesh includes the main mesh; its points are generated rather than interpolated from the main eigenstates. The polarization, Coulomb factors, dielectric solve and CWF contractions are evaluated at the midpoint transfers before their contribution to the real-space tensor is averaged. This is not a replacement of $`v(0)`$ by an averaged bare value followed by a single screening solve. For a 13-cubed main mesh and subdivision $`2,2,2`$ the auxiliary mesh is 52-cubed. Converge the main mesh and central-cell subdivision independently. See [`CRPA_Gamma.c`](../native/src/CRPA_Gamma.c).

## 11. Crystal symmetry and computational reductions

For a space-group operation $`g=(O_g|\mathbf t_g)`$ the PAO Bloch transformation $`\mathscr D_g(\mathbf k)`$ contains site permutations, rotations of the real spherical harmonics and lattice-translation phases. The generalized eigenproblem is compatible with this transformation only if both the Hamiltonian and overlap are covariant. If the representation maps coefficient vectors at $`\mathbf k`$ to $`g\mathbf k`$, the corresponding relations are

```math
\mathscr D_g^\dagger H(g\mathbf k)\mathscr D_g=H(\mathbf k),\qquad \mathscr D_g^\dagger S(g\mathbf k)\mathscr D_g=S(\mathbf k).
```

### 11.1 Atomic-orbital action and the covariant electronic state

If $`g`$ maps site $`\tau_\mu`$ to $`\tau_{\mu'}+\mathbf L_{g\mu}`$, the rotation acts on the real angular functions of the corresponding shell. Denote its matrix by $`R^g_{\mu'\mu}`$ (including the matching site and radial labels). Acting on a lattice-phase Bloch sum and changing the cell index to $`O_g\mathbf T+\mathbf L_{g\mu}`$ gives

```math
[\mathscr D_g(\mathbf k)]_{\mu'\mu}=R^g_{\mu'\mu}\exp[-i(g\mathbf k)\cdot\mathbf L_{g\mu}].
```

Here $`g\mathbf k=O_g\mathbf k`$ modulo a reciprocal vector. The integer-cell translation is distinct from the fractional translation $`\mathbf t_g`$ of the spatial operation. These phases follow from the lattice gauge, without an extra atomic-position phase.

In explicit `covariant` mode, a separate cRPA copy of the real-space $`H/S`$ is averaged over a compatible closed group. Equivalently in the Bloch representation, for $`X=H,S`$,

```math
\overline X(\mathbf k)=\frac1{|\mathcal G|}\sum_{g\in\mathcal G}\mathscr D_g(\mathbf k)^\dagger X(g\mathbf k)\mathscr D_g(\mathbf k).
```

The group property ensures covariance of the averaged matrices. The representative generalized eigenproblems are solved with this averaged metric and the original CWF guide/window prescription. The star is reconstructed by the corresponding orbital and guide transformations. The original SCF and ordinary CWF outputs are not overwritten. The converged SCF chemical potential and temperature are kept; electronic-number changes due to averaging are reported rather than eliminated by an independent chemical-potential fit. Explicit covariant mode is therefore a choice to impose the specified symmetry on the response calculation, not merely a performance switch.

In the orthonormal KS frame let $`V_g(\mathbf k)`$ be the sewing matrix mapping states at $`\mathbf k`$ to $`g\mathbf k`$. If the target is symmetry closed, its CWF sewing matrix $`S_g^d`$ obeys

```math
V_g Q(\mathbf k)=Q(g\mathbf k)S_g^d,\qquad \Pi_d(g\mathbf k)=V_g\Pi_d(\mathbf k)V_g^\dagger.
```

These relations are essential because the weights must refer to the same target subspace at symmetry-related momenta. ### 11.2 Degenerate KS groups and weighted screening

Inside an exactly degenerate energy block $`A`$, an arbitrary rotation of KS eigenvectors changes the diagonal entries of $`\Pi_d`$ in general. The covariant implementation instead diagonalizes the restriction $`P_A=\Pi_A\Pi_d\Pi_A`$ on that block. Let $`U_A`$ be the unitary eigenvector matrix of the restricted projector. Transform the KS columns and the CWF transformation together,

```math
C_A\longmapsto C_A U_A,\qquad Q_A\longmapsto U_A^\dagger Q_A,\qquad U_A^\dagger P_A U_A=\mathrm{diag}(p_A).
```

This leaves $`T=CQ`$ unchanged while choosing a definite set of target weights within the degenerate energy group. Residual rotations within equal-weight eigenspaces leave the weighted transition contraction unchanged. For a group with common energies and occupations at each endpoint, the coherent block contraction of the restricted projectors may be written $`a_{AB}M_{AB}(P_A^*\otimes P_B)M_{AB}^\dagger`$, using columns indexed by the two bands. In the projector-diagonal bases it reduces to the scalar product of the corresponding weights. This is not a claim of coherent projection across distinct-energy bands, nor is it equivalent to replacing the weights by their block average.

The code identifies symmetry-coupled energy groups using the actual little-group representation and an arithmetic error bound derived from the generalized-eigensolver residual $`C^\dagger(HC-SCE)`$ and floating-point scales. Resolved unequal energies are not merged merely because their numerical values are close. When an accepted group is indistinguishable within this bound, its energies are set to a common mean before constructing the window-weighted polar factor and rotating the projector. An inconsistent group or a window splitting a degenerate block is rejected. See `cov_degenerate`, `cov_polar` and `cov_projector` in [CRPA_Main.c](../native/src/CRPA_Main.c). The ordinary non-covariant path does not impose this H/S symmetrization.

Applying the same space-group action to both PAOs induces a pair-coefficient transformation $`D_g^b`$. For a symmetry-compatible response,

```math
P_b^r(g\mathbf q)=D_g^b P_b^r(\mathbf q)(D_g^b)^\dagger,\qquad (D_g^b)^\dagger v(g\mathbf q)D_g^b=v(\mathbf q).
```

The second relation ensures that Coulomb contractions transform consistently even if the coefficient basis is redundant. CWF density-pair vectors also require the induced target-frame transformation. The star of a q point can be reconstructed from a representative only with these transformations, not by multiplying every individual tensor element by the star multiplicity. In particular the phase for the requested lattice translation must be included. The little group (operations preserving a q point modulo a reciprocal vector) permits symmetry-compatible reconstruction of its polarization and, where applicable, symmetry-block decomposition of the dielectric solve. An antiunitary time-reversal relation is separate from a unitary space-group action; dynamic retarded response should not be treated as arbitrary complex conjugation at fixed frequency.

### 11.3 Transfer stars, little groups and dielectric blocks

The reciprocal-column representation of a spatial operation follows from $`\mathbf K'=O_g(\mathbf q+\mathbf G)`$ and the Fourier transform of a translated density. It permutes the selected reciprocal columns and attaches the phase $`e^{-i\mathbf K'\cdot\mathbf t_g}`$. Call the resulting unitary map $`V_g^G`$. At fixed $`\mathbf q`$, let $`\mathcal H_{\mathbf q}`$ be the accepted little group. Partition the electronic mesh into its little-group orbits. If $`K_{\rm rep}`$ is the factor-space polarization formed from one representative per orbit with the actual orbit multiplicity included, the full matrix is

```math
K(\mathbf q,z)=\frac1{|\mathcal H_{\mathbf q}|}\sum_{g\in\mathcal H_{\mathbf q}}V_g^G K_{\rm rep}(\mathbf q,z)(V_g^G)^\dagger.
```

The formula follows because every point of an orbit occurs the same number of times under the full group action. It is essential to retain the representative orbit's actual size, rather than use the group order for every orbit. The CWF target form factors retain their complete electronic-mesh sum.

For a closed group of commuting involutions (after removing irrelevant common projective phases), the one-dimensional characters $`\chi`$ define orthogonal projectors

```math
\mathcal P_\chi=\frac1{|\mathcal H_{\mathbf q}|}\sum_{g\in\mathcal H_{\mathbf q}}\chi(g)^*V_g^G.
```

In a basis adapted to these projectors, the invariant $`K`$ and $`I-K`$ are block diagonal. One may accumulate the diagonal blocks only and contract the corresponding target vectors after independent solves. The implementation uses this or the supported parity decomposition where applicable, with a full group-average/full-matrix path when the required conditions are not satisfied. It does not assume that every non-Abelian group can be diagonalized into scalar character sectors. Solver block alignment and memory availability can change the computational route, not the defining equations.

For the transfer star, let $`U_g`$ be the unitary CWF sewing matrix in the convention

```math
\hat g\,\widetilde w_{a\mathbf k}=\sum_b\widetilde w_{b,g\mathbf k}(U_g)_{ba}
```

up to a common cell-translation phase. A target density product transforms as the product of one conjugated and one unconjugated orbital. Define the pair representation

```math
(\mathscr T_g)_{(a,b),(c,d)}=(U_g)_{ac}^*(U_g)_{bd}.
```

In the code's ordered pair-matrix convention the resulting star transformation is

```math
\mathcal W^r(g\mathbf q,z)=\mathscr T_g\,\mathcal W^r(\mathbf q,z)\,\mathscr T_g^\dagger,
```

with the same transformation for the bare contraction. Here $`(a,b)`$ and $`(c,d)`$ label pair-matrix rows and columns, **not** the four output indices of Section 8. This follows by inserting the transformed density pairs in the invariant Coulomb bilinear form and using the unitarity of $`\mathscr T_g`$. The representative interaction is transformed to each actual star member, with its original $`w_{\mathbf q}`$ and real-space phase from Section 8. A common cell displacement of all participating CWFs cancels in the pair transformation; incompatible separate cell displacements need not close this representation. No scalar star multiplicity can replace the tensor rotation in general. Time reversal for the supported real static nonmagnetic states relates opposite transfers by complex conjugation in consistent gauges; the implementation checks applicability and avoids double counting with spatial or exchange reductions. The same shortcut must not be extrapolated to arbitrary retarded frequencies.

The accepted operations must preserve the discretized meshes, electronic states, target manifold, pair and reciprocal-channel representations. The available modes are `auto`, `covariant`, `time_reversal_only`, and `none`; forcing covariant is not equivalent to auto. Inspect the actual retained operations and representative q points in the log. The explicit covariant production path requires nonmagnetic scalar full-band states, real AO guides with the Poly window, and static reciprocal direct Coulomb screening, under the supported closed group. The ordinary `auto` mode instead selects operations compatible with the electronic data; `time_reversal_only` excludes spatial-group reduction and `none` disables symmetry reduction. See [Usage](USAGE.md). Numerical symmetry reduction and a change of physical exclusion prescription must not be conflated.

## 12. Numerical organization and convergence

The native calculation reuses the converged OpenMX electronic structure and CWFs. It enumerates PAO products, prepares reusable Fourier data, distributes representative q points among MPI groups, accumulates projected transitions in batches, solves the dielectric problem, and contracts the CWF pair vectors. For static negative-semidefinite response, local or distributed Hermitian Gram updates avoid explicitly constructing the dense product-coefficient polarization. Symmetry-compatible block reductions and shared Coulomb data can reduce work. These optimizations do not themselves define a different physical model; the reduced dielectric cutoff, by contrast, is an explicit approximation to screening.

### 12.1 Direct contraction and parallel organization

For a direct reciprocal factor, the expensive transition projection can be rearranged before forming the Gram matrix:

```math
\widehat m_{nm,\gamma}(\mathbf k,\mathbf q)=\sum_{\mu\nu} C_{\mu n}^*(\mathbf k)C_{\nu m}(\mathbf k+\mathbf q)\underbrace{\sum_{\mathbf R} B_{(\mu,\nu,\mathbf R),\gamma}^*e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}}_{A_{\mu\nu,\gamma}(\mathbf k+\mathbf q;\mathbf q)}.
```

The inner sum is a lattice Fourier contraction for each AO pair, not a KS plane-wave expansion. Grouping the translations allows batched matrix multiplications and, where appropriate, a discrete lattice FFT. Equivalent local Coulomb-product data and the radial transform tables can be reused across transfers; the $`\mathbf q`$-dependent Coulomb factors and dielectric matrices are still computed for the actual transfer. For the strict static case define a transition matrix with columns $`X_t=\sqrt{-a_t(1-\alpha_t)}\widehat m_t`$. Then $`K=-XX^\dagger`$. Dividing its columns among MPI ranks gives $`K=-\sum_j X_jX_j^\dagger`$, so local Hermitian Gram products followed by a reduction are mathematically the same contraction as distributed Gram accumulation. The code selects the compatible local or distributed BLAS/ScaLAPACK path based on matrix dimensions, symmetry and working-memory availability. MPI q groups distribute independent representative transfers; individual target matrices are Fourier accumulated with their own weights. No explicit $`N_p\times N_p`$ screened matrix or full inverse is needed in the factor-space route.

### 12.2 Numerical convergence

Converge separately:

- The SCF numerical integration, PAO basis, and number of retained KS bands.
- The CWF target definition and its guide/window settings (these specify a model, not merely a numerical tolerance).
- The electronic and transfer momentum meshes, temperature and Gamma-cell midpoint subdivision.
- The full Coulomb cutoff, dielectric cutoff, product-metric tolerances where applicable, Fourier angular/radial quadrature, multipole truncation and radial-transform interpolation.
- The requested frequency arguments and lattice translations for the intended physical application.

For a tensor $`U`$ and a reference $`U_{\rm ref}`$ evaluated in the same target frame, compare $`\max_i|U_i-U_{\rm ref,i}|`$ and $`\|U-U_{\rm ref}\|_F/\|U_{\rm ref}\|_F`$ (when the denominator is nonzero), rather than only orbital averages. Preserve the complex components and compare the same translations, orbital indices and frequencies. A finite-cutoff reference is not an extrapolated infinite-cutoff result. Different target gauges require transforming the complete four-index tensor before orbital-resolved comparisons. Identical nominal cutoffs in a PAO-product method and a plane-wave wavefunction method do not guarantee identical truncation errors.

## 13. Demonstrated scope and limitations

Static calculations have completed for cubic SrVO3 (three t2g CWFs), GaAs (eight s/p guides), and La2CuO4 (five Cu d guides). Version 0.2.0 extends the demonstrated functional scope with periodic magnetic and SOC calculations, isolated closed/open-shell calculations, complex frequencies, selected output and independent target selection. The earlier static benchmarks remain scalar-specific. See Section 15 for supported combinations, numerical evidence and limitations. A reduced dielectric cutoff is not a universal material-independent accuracy setting.

The supplied SrVO3 light example ran successfully with an executable built from official OpenMX 4.0.1, using a 7-cubed main mesh, 28-cubed auxiliary mesh, 70 KS bands, three t2g CWFs, 5 Ry full-basis screening and four lattice translations. SCF converged, all 20 representative q points completed, and all 324 complex entries were finite. This example verifies ordinary operation, not convergence of physical interaction parameters. Reduced-cutoff screening has been exercised in the static material calculations; the light example uses full screening.

## 14. References and implementation map

- [OpenMX 4.0 manual](https://www.openmx-square.org/openmx_man4.0/): nonorthogonal PAOs, KS calculations and closest Wannier functions.
- T. Ozaki, *Closest Wannier functions to a given set of localized orbitals*, Phys. Rev. B **110**, 125115 (2024), [DOI](https://doi.org/10.1103/PhysRevB.110.125115).
- S. L. Adler, *Quantum theory of the dielectric constant in real solids*, Phys. Rev. **126**, 413 (1962), [DOI](https://doi.org/10.1103/PhysRev.126.413); N. Wiser, *Dielectric constant with local field effects included*, Phys. Rev. **129**, 62 (1963), [DOI](https://doi.org/10.1103/PhysRev.129.62).
- F. Aryasetiawan et al., *Frequency-dependent local interactions and low-energy effective models from electronic structure calculations*, Phys. Rev. B **70**, 195104 (2004), [DOI](https://doi.org/10.1103/PhysRevB.70.195104).
- [CITATION.cff](../CITATION.cff): software citation. Cite the relevant CWF and cRPA literature as well.

| Native source | Role |
|---|---|
| [CRPA_CWF.c](../native/src/CRPA_CWF.c) | CWF coefficient mixing and overlap-based target weights |
| [CRPA_Pair.c](../native/src/CRPA_Pair.c) | PAO-pair enumeration and transition / target form factors |
| [CRPA_Polarization.c](../native/src/CRPA_Polarization.c) | Weighted transition amplitudes and finite-temperature response |
| [CRPA_Coulomb.c](../native/src/CRPA_Coulomb.c) | Coulomb integrals and reciprocal form factors |
| [CRPA_Screening.c](../native/src/CRPA_Screening.c) | Screening algebra |
| [CRPA_Gamma.c](../native/src/CRPA_Gamma.c) | Auxiliary mesh and Gamma-cell quadrature |
| [CRPA_DistributedQ.c](../native/src/CRPA_DistributedQ.c) | Distributed q-point contractions and reciprocal cutoff separation |
| [CRPA_Main.c](../native/src/CRPA_Main.c) | Covariant electronic-state construction, star restoration and real-space Fourier accumulation |
| [CRPA_Production.c](../native/src/CRPA_Production.c) | Production calculation and four-index output |

## 15. Extended modes in v0.2.0

### Electronic states and target subspace

In the nonorthogonal PAO basis with overlap S, use C^H S C = I and A = C Q for the localized CWF coefficients. The target weight is d_n = (Q Q^H)_nn, with the existing target-projector rotation in numerically degenerate blocks. Standard OpenMX AO, HO and MO guides and the existing explicit NC complex linear-combination guides are unchanged. Do not interpret a guide reference center as a computed Wannier charge centroid.

The charge vertex sums spin amplitudes coherently before forming the transition outer product. Nonmagnetic scalar states carry degeneracy 2; CL and NC spinor states carry degeneracy 1. CL spin-forbidden transitions are excluded. Kramers partners are not counted twice.

```math
P^r_{IJ}(\mathbf q,z)=g_s\sum_{\mathbf k,n,m}w_\mathbf k
\frac{f_{n\mathbf k}-f_{m,\mathbf{k+q}}}{z+\epsilon_{n\mathbf k}-\epsilon_{m,\mathbf{k+q}}}
(1-d_{n\mathbf k}d_{m,\mathbf{k+q}})M_{I,nm} M_{J,nm}^*
```

RPA omits the factor 1-d_n d_m. The established finite-temperature divided difference handles near-degenerate static transitions. The independent target selection described below extends the target definition without changing the occupation rule.

### Coulomb and screening

Periodic reciprocal-direct response uses the existing Gamma-cell quadrature and zero-average periodic kernel. Isolated Cluster uses finite-system overlapping PAO pairs and continuous 1/r Coulomb quadrature, without periodic images, auxiliary k mesh or volume normalization. The isolated thermal static residual response is fixed-N, using the existing residual-first correction; the dynamic response is collisionless. Integer closed shells retain the existing separate branch.

With v = L^H L, K(z) = L P^r(z) L^H, define

```math
X(z)=[I-K(z)]^{-1} F_H,\quad F_H=L F,\quad
V=F_H^\dagger F_H,\quad W(z)=F_H^\dagger X(z).
```

Static screening uses the existing Hermitian Cholesky solve; nonzero complex frequency uses the existing general complex linear solve. Bare interaction is frequency independent. A reduced dielectric cutoff is still restricted to static periodic reciprocal direct.

### Direct selected output

Let S contain the unique CWF pair columns required by requested four-index tuples. For a request (a,b,c,d), the zero-based dense pair indices are (c-1)+N_w(a-1) and (b-1)+N_w(d-1). Compact indices i,j refer to those columns in S. The implementation forms F_S, not the entire F, and solves

```math
X_S(z)=[I-K(z)]^{-1} L F_S,\qquad
W_{ij}(z)=(L F_S)_i^\dagger (X_S)_j(z).
```

The polarization and its fixed-N correction are unchanged by selection. Only the output vertices, right-hand sides and final contractions are reduced. Periodic reciprocal-direct uses the existing distributed selected projection. Isolated supplied-L uses the same spin-summed charge vertex with compact pair columns, and the existing distributed or root-dense solver; selected inner products replace the dense Gram output. Neither path allocates a full four-index tensor for selected output.

Per R and frequency, full output contains N_w^4 complex elements, selected output N_sel. Pair-column workspace scales with N_pair_selected instead of N_w^2; screening matrix dimensions do not shrink solely from output selection. The solve cost savings depend on the number of distinct requested pair columns, not simply the number of output rows. In the I2 SOC same-capture comparison, all 56 selected rows agreed with the corresponding full tensor to 7.772e-16 Ha or better. Independent SCF/CWF runs nevertheless differed by several meV; the guide/subspace origin of this difference remains unconfirmed. Output selection is not a guarantee of independent target-subspace reproducibility.

### Symmetry and complex frequencies

For a unitary CWF sewing U, D_(a,b),(c,d)=conj(U_ac) U_bd, the full-tensor relation is W(gq,z)=D W(q,z) D^H. For an antiunitary operation the full-tensor relation at the same complex z uses W(q,z)^T instead:

```math
D W(z)^T D^\dagger = [D^* W(z) D^T]^T.
```

For a mixed/dynamic frequency list the selected path uses the conjugated sewing and swaps the two compact pair indices for antiunitary arms. It does not conjugate a complex-frequency W. The static-only selected reconstruction remains unchanged. Scalar covariant auxiliary generation remains static AO/Poly only. Spinor finite-q symmetry uses existing electronic/target certification, with full Gamma subcell quadrature and existing frequency restrictions. Failed explicit symmetry is an error; auto can fall back to full q where supported. Numerical TR projection remains opt-in and is not a prerequisite for ordinary SOC cRPA. Numerical TR reconstruction is not established for ordinary SOC calculations; use full q and TR projection off.

### Output and guide semantics

The 18-column complex output contract is preserved. R=0 is intracell, or a finite-system sentinel for Cluster. For selected output, an additional CWF_SITE comment gives the site/group ID (0 if undefined for a custom guide). Hubbard selects direct terms and exchange at R=0; onsite selects all four indices belonging to one known site/group at R=0, independent of column order. Distance selects direct terms using the actual reference-center positions and the requested cell displacement. AO/HO use atomic positions, standard MO uses its existing group reference center (arithmetic mean of group atom positions), explicit guides use supplied centers in bohr. Undefined centers/sites are not silently assigned a physical distance or onsite interpretation. These are non-antisymmetrized tensors; a spinor self_direct element is not a physical same-state Hubbard interaction.

### Independent construction and correlated subspaces

The construction polar factor is retained in full: $`Q_W=UV^\dagger`$. A fixed column-selection matrix $`T`$ defines $`Q_D=Q_WT`$ and the external CWF coefficients $`B_D=C_{\mathrm{KS}}Q_D`$. No second SVD is performed. In the orthonormal KS basis the diagonal target weight is $`d_n=\sum_{a\in D}|(Q_D)_{na}|^2`$, with $`\sum_n d_n=N_D`$. For NM the existing spin degeneracy is 2; CL and NC use explicit spin and degeneracy 1.

An optional independent hard energy interval defines $`p_n=\chi(\epsilon_n-\mu)d_n`$ with inclusive endpoints, and $`\chi=1`$ when no interval is specified. The residual transition factor remains $`1-p_np_m`$. This is an optional energy-restricted weighted prescription, not generally an orthogonal projector. Transitions outside or crossing the interval remain in the residual response. The full KS sum, occupations, bare interactions and construction Hamiltonian are not truncated by the interval. The selected external CWF coefficients are independent of the energy mask. RPA allows orbital selection but not an energy mask.

Selected columns are captured from the full block-cyclic polar matrices on both primary and auxiliary meshes. For nontrivial target selection or a mask, roundoff-degenerate KS blocks are diagonalized with respect to the selected projector before applying the mask; CL spin blocks remain separate. This uses the existing complete-basis gauge algorithm, generalized to NM and isolated capture. Nontrivial target selection is restricted to a complete KS basis, ordinary capture, replicated coefficients, and no response symmetry (auto explicitly falls back to none). Explicit covariant/TR and numerical TR projection with a nontrivial selection or mask are not yet supported. Existing all-column, no-mask inputs retain the existing paths. The full CWF Hamiltonian and ordinary CWF outputs remain unchanged.

The actual cRPA energy range is a separate model choice; it is not automatically copied from the CWF construction interval. Five small periodic and isolated NM/CL/NC target-selection cases completed successfully; this is functionality evidence, not material convergence. Earlier extended-mode examples have not all been repeated on the final F2 executable.

### Numerical diagnostics and Fourier factor optimization

The optional scalar periodic reciprocal overlap check uses the unweighted K=0 multipole coefficient, not the singular Coulomb kernel. The pair integral is sqrt(4π) times the L=0 radial transform at K=0. The Bloch sum gives S_quad(k); the code reports max diagonal/off-diagonal deviations, RMS and worst k/band indices of C† S_quad(k) C − I. This is a zero-momentum diagnostic, not a finite-K or Lmax convergence proof. No correction or acceptance threshold is imposed.

H1 retains the prepared row plan and bounded high-G workspaces (up to 1024 columns, 64 MiB/rank for tile workspace, not total RSS). F1 reuses harmonic normalization constants, exact identical-center phases and product-ID metadata. F2 groups columns by the exact four-point interpolation stencil, with at most four G columns and disjoint 32-ID chunks. Each G retains its own weights, harmonics, phase and scale. FP64 SIMD-oriented arithmetic preserves the l/m accumulation structure and original output column indices. The additional F2 heap scratch is capped at 8 MiB/rank per call; missing sharing or metadata, small plans and allocation/budget failure fall back to F1 before output. No full-table transpose, approximate merging, or physics approximation is added.

Detailed timers report root and maximum-rank local sums for setup, allocation/plan, mapping, fill, explicit agreement, projection, Gram/selected contraction and release. Maxima of different stages need not refer to the same rank and must not be added as a wall time. F2 counters are root-local; logical stencil reuse is not measured DRAM traffic. See [Release Notes](../RELEASE_NOTES.md) for the cumulative benchmark and numerical limitations.
