# Analytical framework of the fixed-population magnetic forward model

This document states the equations solved by the forward model. The companion
[forward_model.md](forward_model.md) describes how to run it and how the input
file is read.

The line considered is Sr I 4607 Å, a $`J_l=0\rightarrow J_u=1`$ transition.

## 1. Assumptions

- 1D plane-parallel atmosphere.
- Two-level atom with complete frequency redistribution.
- The lower level ($`J_l=0`$) carries no alignment.
- Level populations $`n_l, n_u`$, radiation tensors $`\bar J^K_Q`$, continuum
  opacity and boundary conditions are prescribed and **held fixed**. Nothing is
  iterated to self-consistency.
- Only the alignment (rank 2) of the upper level is included. Its orientation
  (rank 1) is neglected.
- Stimulated emission is included in the line opacity, but its effect on the
  alignment is neglected.
- Linear Zeeman regime.

Unresolved (microturbulent) magnetic fields and horizontal velocities exist in
the code but are not covered here.

## 2. Geometry and conventions

**Frames.** In the vertical frame, $`z`$ points outward. A ray propagating towards
the observer has direction $`\hat{\mathbf n}(\theta,\chi)`$ with $`\mu=\cos\theta`$.

**Polarization basis.** With $`\hat{\mathbf e}_\theta,\hat{\mathbf e}_\chi`$ the
spherical unit vectors of $`\hat{\mathbf n}`$,

```math
\hat{\mathbf e}_1=\cos\gamma\,\hat{\mathbf e}_\theta+\sin\gamma\,\hat{\mathbf e}_\chi,
\qquad
\hat{\mathbf e}_2=\hat{\mathbf n}\times\hat{\mathbf e}_1 .
```

$`Q>0`$ is linear polarization along $`\hat{\mathbf e}_1`$, $`U>0`$ is at $`+45^\circ`$
towards $`\hat{\mathbf e}_2`$ (counterclockwise seen by the observer), and $`V>0`$
is right-circular polarization (clockwise seen by the observer). The value
$`\gamma=90^\circ`$ places $`+Q`$ parallel to the solar limb.

**Magnetic field.** The strength is $`B`$, the inclination from $`+z`$ is
$`\theta_B`$, and the azimuth from $`+x`$ is $`\chi_B`$:

```math
\hat{\mathbf b}=(\sin\theta_B\cos\chi_B,\ \sin\theta_B\sin\chi_B,\ \cos\theta_B).
```

**Field relative to the ray.** $`\Theta`$ is the angle between the field and the
ray, and $`X`$ is the azimuth of the field on the plane of the sky:

```math
\cos\Theta=\hat{\mathbf b}\cdot\hat{\mathbf n},\qquad
X={\rm atan2}(\hat{\mathbf b}\cdot\hat{\mathbf e}_2,\ \hat{\mathbf b}\cdot\hat{\mathbf e}_1).
```

**Spherical basis along the field.** With
$`\hat{\mathbf e}_{\theta_B},\hat{\mathbf e}_{\chi_B}`$ the spherical unit vectors
of $`\hat{\mathbf b}`$,

```math
\mathbf u_0=\hat{\mathbf b},\qquad
\mathbf u_{\pm1}=\mp\frac{\hat{\mathbf e}_{\theta_B}\pm i\,\hat{\mathbf e}_{\chi_B}}{\sqrt2}.
```

The index $`q=0,\pm1`$ labels both these vectors and the upper-level magnetic
substates.

## 3. Atomic and atmospheric quantities

| Symbol | Definition |
| --- | --- |
| $`\nu_L`$ | Larmor frequency, $`1.3996\times10^6\,B`$ Hz with $`B`$ in gauss |
| $`g_u`$ | Landé factor of the upper level (here 1) |
| $`H_u`$ | $`2\pi\nu_L g_u/A_{ul}`$; $`H_u\simeq B/22.86\,{\rm G}`$ for this line |
| $`a`$ | $`1+(C_{ul}+D^{(2)})/A_{ul}`$, collisional damping of alignment |
| $`\Delta\nu_D`$ | $`(\nu_0/c)\sqrt{2kT/m+v_{\rm turb}^2}`$ |
| $`\Delta\lambda_D`$ | $`\lambda_0\,\Delta\nu_D/\nu_0`$ |
| $`v_B`$ | $`g_u\nu_L/\Delta\nu_D`$, Zeeman shift in Doppler units |
| $`a_V`$ | Voigt damping parameter |
| $`\kappa(N)`$ | $`3\lambda_0^2 A_{ul}N/(8\pi^{3/2}\Delta\nu_D)`$, line strength for a density $`N`$ |

Here $`C_{ul}`$ is the inelastic collision rate and $`D^{(2)}`$ the elastic
depolarization rate.

## 4. Radiation field tensor

The profile-averaged radiation field enters through the irreducible tensor

```math
\bar J^K_Q=\oint\frac{d\Omega}{4\pi}\int d\nu\,\phi(\nu)
\sum_{i=0}^{3}\mathcal T^K_Q(i,\boldsymbol\Omega)\,S_i(\nu,\boldsymbol\Omega),
\qquad
\bar J^K_{-Q}=(-1)^Q\big(\bar J^K_Q\big)^*,
```

where $`S_i=(I,Q,U,V)`$ is the incident Stokes vector, $`\phi`$ the normalized
absorption profile and $`\mathcal T^K_Q`$ the geometric tensors of Landi
Degl'Innocenti & Landolfi (2004, LL04; Table 5.6).

The supplied model includes $`\bar J^0_0`$ and $`\bar J^2_0`$. The latter
describes radiation anisotropy and is generally nonzero, although it may vanish
or change sign at particular heights. Among the rank-2 components, only
$`\bar J^2_0`$ is supplied in the vertical frame; rotation into the magnetic
frame can produce nonzero $`\bar J^2_{Q\ne0}`$ components.

The rank-2 radiation tensor pumps the alignment-dependent emission, while
$`n_u`$ sets the isotropic emission in this model (Section 8).

## 5. Atomic alignment

Rotate the radiation tensor into the frame whose quantization axis is the field:

```math
\big[\bar J^2_Q\big]_B=\sum_P \mathsf D_{PQ}\,\bar J^2_P,\qquad
\mathsf D_{PQ}=e^{-iP\chi_B}\,d^2_{PQ}(\theta_B),
```

where $`d^2_{PQ}`$ is the reduced Wigner matrix. In this frame statistical
equilibrium is diagonal in $`Q`$. The alignment in source-function units is

```math
\boxed{\sigma^2_Q=\frac{\big[\bar J^2_Q\big]_B^{*}}{a+iQH_u}}
```

The complex conjugate arises because the coherence $`\rho^2_Q`$ is pumped by
$`(-1)^Q\bar J^2_{-Q}=(\bar J^2_Q)^*`$.

With only $`J\equiv\bar J^2_0`$ in the vertical frame:

| $`Q`$ | $`\sigma^2_Q`$ |
| --- | --- |
| $`0`$ | $`(3\cos^2\theta_B-1)\,J/(2a)`$ |
| $`\pm1`$ | $`\pm\sqrt{3/2}\,\sin\theta_B\cos\theta_B\,J/(a\pm iH_u)`$ |
| $`\pm2`$ | $`\sqrt{3/8}\,\sin^2\theta_B\,J/(a\pm2iH_u)`$ |

- $`\sigma^2_0`$ is unaffected by precession.
- $`\sigma^2_Q`$ does not depend on $`\chi_B`$ for an axisymmetric radiation field.
- As $`H_u\rightarrow\infty`$, only $`\sigma^2_0`$ survives.

## 6. Zeeman profiles

The three Zeeman components have complex profiles

```math
\varphi_q=H_q+iL_q=w(v_q+ia_V),
\qquad
v_q=\frac{\lambda_0\,(1-v_z\mu/c)-\lambda}{\Delta\lambda_D}-q\,v_B,
```

where $`w`$ is the Faddeeva function, $`H_q`$ the Voigt function, $`L_q`$ the
associated dispersion profile and $`v_z`$ the vertical velocity (positive
outward). The model uses a wavelength grid, so $`v_q`$ is linear in wavelength.
The frequency form $`(\nu-\nu_0-q\,g_u\nu_L)/\Delta\nu_D`$ (at $`v_z=0`$) differs
from it at relative order $`(\lambda-\lambda_0)/\lambda_0`$.

## 7. Propagation matrix

The propagation matrix is

```math
\mathsf K=\begin{pmatrix}
\eta_I&\eta_Q&\eta_U&\eta_V\\
\eta_Q&\eta_I&\rho_V&-\rho_U\\
\eta_U&-\rho_V&\eta_I&\rho_Q\\
\eta_V&\rho_U&-\rho_Q&\eta_I
\end{pmatrix}.
```

Let $`\kappa_K=\kappa(n_l-n_u/3)`$, $`\bar H=(H_{+1}+H_{-1})/2`$ and
$`\bar L=(L_{+1}+L_{-1})/2`$. Then

```math
\begin{aligned}
\eta_I&=\frac{\kappa_K}{2}\left[H_0\sin^2\Theta+\bar H\,(1+\cos^2\Theta)\right]+\chi_c,\\
\eta_Q&=\frac{\kappa_K}{2}\,(H_0-\bar H)\sin^2\Theta\cos2X,\\
\eta_U&=\frac{\kappa_K}{2}\,(H_0-\bar H)\sin^2\Theta\sin2X,\\
\eta_V&=\frac{\kappa_K}{2}\,(H_{-1}-H_{+1})\cos\Theta,\\
\rho_Q&=-\frac{\kappa_K}{2}\,(L_0-\bar L)\sin^2\Theta\cos2X,\\
\rho_U&=-\frac{\kappa_K}{2}\,(L_0-\bar L)\sin^2\Theta\sin2X,\\
\rho_V&=-\frac{\kappa_K}{2}\,(L_{-1}-L_{+1})\cos\Theta .
\end{aligned}
```

The signs of the $`\rho`$ terms depend on how $`v_q`$ is defined. Check them when
comparing with the literature.

The propagation matrix **does not depend on the atomic alignment**.

## 8. Emissivity

The emissivity has a continuum, an isotropic and an anisotropic part:

```math
j_i=\chi_c B_\nu(T)\,\delta_{iI}+S_L\,\eta_i^{\rm line}+j_i^{\rm an},
\qquad
S_L=\frac{2h\nu_0^3/c^2}{3n_l/n_u-1}.
```

Here $`\eta_i^{\rm line}`$ is $`(\eta_I-\chi_c,\eta_Q,\eta_U,\eta_V)`$ and
$`B_\nu`$ is the Planck function at the grid frequency.

### 8.1 Anisotropic part

The upper-level density matrix produced by the anisotropic radiation, in
source-function units, is

```math
\rho_{qq'}=\frac{\mathbf u_q^\dagger\,\mathsf R\,\mathbf u_{q'}}{a+i(q-q')H_u}.
```

$`\mathsf R`$ is the anisotropic (traceless) part of the pumping radiation,
written as a $`3\times3`$ Cartesian tensor:
$`\mathsf R=3\langle\mathbf E\mathbf E^\dagger\rangle-\bar J^0_0\,\mathsf 1`$,
where the average is over directions and the line profile and the trace of
$`\mathbf E\mathbf E^\dagger`$ is the intensity.

The emission coherency matrix ($`\alpha,\beta=1,2`$) is

```math
C_{\alpha\beta}=\sum_{qq'}\rho_{qq'}\,
(\hat{\mathbf e}_\alpha\cdot\mathbf u_q)\,
(\hat{\mathbf e}_\beta\cdot\mathbf u_{q'})^*\,
\frac{\varphi_q+\varphi_{q'}^*}{2},
```

and

```math
\begin{pmatrix}j^{\rm an}_I\\ j^{\rm an}_Q\\ j^{\rm an}_U\\ j^{\rm an}_V\end{pmatrix}
=\frac{\kappa(n_l)}{2}\,{\rm Re}
\begin{pmatrix}C_{11}+C_{22}\\ C_{11}-C_{22}\\ C_{12}+C_{21}\\ i\,(C_{21}-C_{12})\end{pmatrix}.
```

### 8.2 Link to the alignment tensor

The two representations are related by the Wigner 3-j symbol, with $`Q=q-q'`$:

```math
\mathbf u_q^\dagger\,\mathsf R\,\mathbf u_{q'}
=\sqrt{15}\,(-1)^{1-q}
\begin{pmatrix}1&1&2\\ q&-q'&-Q\end{pmatrix}
\big[\bar J^2_Q\big]_B^{*}.
```

For the supplied model, with only $`\bar J^2_0`$,

```math
\mathsf R=\frac{\bar J^2_0}{\sqrt2}\,(\mathsf 1-3\,\hat{\mathbf z}\hat{\mathbf z}^{\sf T}),
\qquad
\mathbf u_q^\dagger\mathsf R\,\mathbf u_{q'}=\frac{\bar J^2_0}{\sqrt2}\,
(\delta_{qq'}-3z_qz_{q'}),
```

```math
z_0=\cos\theta_B,\qquad z_{\pm1}=\pm\frac{\sin\theta_B}{\sqrt2}.
```

### 8.3 Irreducible-tensor form

The code evaluates the same emissivity as

```math
j^{\rm an}_i=\sqrt\pi\,\kappa(n_l)\,{\rm Re}\sum_{K=0}^{2}\sum_{Q=-K}^{K}
\Phi^{2K}_Q\,\mathcal T^K_Q(i,\boldsymbol\Omega_B)\,\sigma^2_Q,
```

where $`\Phi^{2K}_Q`$ are the generalized profiles built from
$`(\varphi_q+\varphi_{q'}^*)/(2\sqrt\pi)`$, and $`\boldsymbol\Omega_B`$ is the ray
direction in the magnetic frame. $`Q,U`$ are then rotated back to the
$`\hat{\mathbf e}_1,\hat{\mathbf e}_2`$ basis.

## 9. Continuum and boundary conditions

The continuum is unpolarized and thermal. Its opacity is inferred at line
centre as

```math
\chi_c(z)=\chi_{\rm tot}(z)-\eta_I^{\rm line}(z;\lambda_0,\,B=0,\,v_z=0),
```

where $`\chi_{\rm tot}`$ follows from the tabulated line-centre optical depth
$`\tau_k`$ (index $`k=0`$ at the top, $`\Delta z_k>0`$):

```math
\chi_{{\rm tot},0}=\frac{2\tau_0}{\Delta z_0},\qquad
\chi_{{\rm tot},k+1}=\frac{2(\tau_{k+1}-\tau_k)}{\Delta z_k}-\chi_{{\rm tot},k}.
```

The boundary conditions are no incident radiation at the top grid point, and
$`\mathbf I=(B_\nu(T),0,0,0)^{\sf T}`$ entering at the bottom. The optical depth
of the half-cell above the top grid point is not traversed.

## 10. Radiative transfer

Along a ray, with $`ds=dz/\mu`$,

```math
\frac{d\mathbf I}{ds}=\mathbf j-\mathsf K\,\mathbf I .
```

The emergent Stokes vector is

```math
\mathbf I(z_{\rm top})=\mathsf O(z_{\rm top},z_{\rm bot})\,\mathbf I(z_{\rm bot})
+\frac1\mu\int_{z_{\rm bot}}^{z_{\rm top}}
\mathsf O(z_{\rm top},z)\,\mathbf j(z)\,dz,
```

where the evolution operator satisfies

```math
\frac{\partial\mathsf O(z_{\rm top},z)}{\partial z}
=\frac1\mu\,\mathsf O(z_{\rm top},z)\,\mathsf K(z),
\qquad \mathsf O(z_{\rm top},z_{\rm top})=\mathsf 1 .
```

The code solves this numerically with the DELO-linear method.

## 11. Analytical limits

**No anisotropy** ($`\bar J^2_Q=0`$). The line emissivity is
$`S_L\,\eta_i^{\rm line}`$, so the line source function is unpolarized and all
polarization is due to the Zeeman effect.

**No field.** The result is independent of $`\theta_B,\chi_B`$. For a single
unpolarized incident beam, with $`\bar J^0_0`$ and $`\bar J^2_Q`$ computed from it
and the isotropic source set to $`\bar J^0_0`$, the line emissivity follows
Rayleigh scattering: $`3/2`$ of the isotropic value in the forward direction, and
$`3/4`$ with 100% linear polarization at $`90^\circ`$.

**Strong-field (Hanle saturation).** $`\sigma^2_{Q\ne0}\rightarrow0`$.

**Horizontal field** ($`\theta_B=90^\circ`$, only $`\bar J^2_0`$):

```math
\sigma^2_0=-\frac{J}{2a},\qquad\sigma^2_{\pm1}=0,\qquad
\sigma^2_{\pm2}=\sqrt{\frac38}\,\frac{J}{a\pm2iH_u}.
```

**Hanle rotation.** Take a horizontal field pointing at an observer at the limb
($`\mu\rightarrow0`$, $`\chi=\chi_B=0`$, $`\gamma=90^\circ`$), and let $`h=H_u/a`$.
For the line-integrated emissivity,

```math
j_Q+ij_U=\frac{j_Q^{B=0}}{1-2ih},\qquad
\frac{j_Q}{j_Q^{B=0}}=\frac1{1+4h^2},\qquad\frac{j_U}{j_Q}=2h .
```

At line centre the coherence profile $`(\varphi_{+1}+\varphi_{-1}^*)/2`$ adds a
phase. For weak damping and small $`v_B`$,

```math
\frac{j_U}{j_Q}\simeq\tan\left(\arctan 2h+\frac{2v_B}{\sqrt\pi}\right).
```

## 12. Where the magnetic field enters

| Quantity | Through | Affects |
| --- | --- | --- |
| Hanle precession | $`H_u`$, only for coherences $`q\ne q'`$ | $`\mathbf j`$ |
| Zeeman splitting | $`v_B`$ in $`\varphi_q`$ | $`\mathbf j`$ and $`\mathsf K`$ |
| Field direction | $`\mathbf u_q`$; $`\Theta`$, $`X`$ | $`\mathbf j`$ and $`\mathsf K`$ |

### Outlook: response functions

This step is **not yet derived in detail or checked against the code**. For a
perturbation $`\delta p(z)`$ of a magnetic parameter, first-order perturbation of
the transfer equation gives

```math
\delta\mathbf I(z_{\rm top})=\int\mathbf R_p(z)\,\delta p(z)\,dz,
\qquad
\mathbf R_p(z)=\frac1\mu\,\mathsf O(z_{\rm top},z)
\left[\frac{\partial\mathbf j}{\partial p}
-\frac{\partial\mathsf K}{\partial p}\,\mathbf I(z)\right].
```

The code currently computes nodal responses by finite differences (see
[forward_model.md](forward_model.md)).

## 13. Correspondence with the code

All files are in
[`Polarization-in-spectral-lines/SolveRTE`](../Polarization-in-spectral-lines/SolveRTE/).

| Quantity | Function |
| --- | --- |
| $`\bar J^K_Q`$ | `radiation_tensors_from_model`, `jkq_from_stokes` |
| $`\mathsf D`$ | `wigner_D2` |
| $`\sigma^2_Q`$ (`rho2`) | `rho2_magnetic` |
| Ray geometry in the magnetic frame | `magnetic_frame_geometry` |
| $`\varphi_q`$, $`\Phi^{KK'}_Q`$ | `phi_table`, `phi_table_disp` |
| $`\mathbf j`$, $`\mathsf K`$ | `point_emission_and_propagation` |
| $`\chi_c`$ | `continuum_from_line_center` |
| Transfer | `solve_delo` |
| Forward model | `physical_flow` |
| Nodal response functions | `magnetic_response` |

## 14. Numerical verification

The following comparisons were made with the code:

| Check | Agreement |
| --- | --- |
| An independent dipole model against $`\mathbf j`$ and all seven coefficients of $`\mathsf K`$, 40 random geometries | about $`10^{-15}`$ (relative) |
| Closed forms of Sections 7 and 8, random geometries | about $`10^{-15}`$ (relative) |
| Relation of Section 8.2, random radiation fields | about $`10^{-16}`$ (absolute) |
| Sections 6–9 assembled at every depth of the FAL-C model, solved with `solve_delo`, against `physical_flow` | about $`10^{-11}`$ of the peak intensity |

The last check used $`(B,v_z,D^{(2)})=(0,0,0)`$, $`(20\,{\rm G},2\,{\rm km/s},0)`$
and $`(300\,{\rm G},-1.5\,{\rm km/s},5\times10^7\,{\rm s^{-1}})`$.

These were one-off checks and are not part of the test suite. The Rayleigh limit
is covered by a regression test in
[test_plot_model_file.py](../Polarization-in-spectral-lines/SolveRTE/test_plot_model_file.py).

The equations have not been compared line by line with LL04 <b>yet</b>.

## References

- Landi Degl'Innocenti, E. & Landolfi, M. (2004), *Polarization in Spectral
  Lines*, Kluwer.
- Landi Degl'Innocenti, E. & Landi Degl'Innocenti, M. (1977), *Astron.
  Astrophys.* **56**, 111 (response functions).
- Ruiz Cobo, B. & del Toro Iniesta, J. C. (1992), *Astrophys. J.* **398**, 375
  (response functions and inversion).
