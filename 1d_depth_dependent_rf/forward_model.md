# Fixed-population magnetic forward model

This guide follows the model-file workflow in
[`plot_physical_flow.py`](../Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py).
It calculates emergent Stokes spectra for prescribed atmospheric properties,
level populations and radiation-field tensors. It is the forward-model part of
the [response-function plan](flow.md); it does **not** calculate response
functions self-consistently or iterate the radiation field to NLTE
self-consistency. Optional magnetic RFs are computed with those inputs fixed.

## Controlled Hanle and alignment comparison

From the repository root, run the initial case-3 field scan with:

```bash
python Polarization-in-spectral-lines/SolveRTE/compare_hanle_zeeman.py \
  --theta 90 --chi 0 --mu 0.5 \
  --outdir Polarization-in-spectral-lines/SolveRTE/plots_hanle_zeeman_case3_mu05
```

The output directory must not already exist. The default field strengths are
0, 1, 5, 10, 20, 50, 100, 200 and 500 G; use `--fields` to select an
increasing sequence. `--n-lambda` and `--extent` control the wavelength
sampling, `--d2` sets elastic depolarization in s⁻¹, and `--help` lists the
other geometry and model options. This comparison uses DELO, an inferred
gray thermal continuum, the same fixed populations and continuum boundary in
every run, zero unresolved field and velocity, and a 90° Stokes reference.

At each field the script solves:

* **A, no alignment:** all supplied rank-2 radiation tensors are zero.
* **B, no Hanle:** the prescribed tensors are retained, but the
  magnetic precession term in the upper-level alignment is suppressed.
* **C, full:** the usual model, including precession.

The actual magnetic field remains present in Zeeman emission, opacity and
magneto-optical propagation in all three cases. The `comparison_ABC_*.png`
maps show A, B and C side by side for I, Q, U and V, and
`profiles_ABC_*.png` overlays their spectra at each field strength.
`profiles_vs_field_A.png`, `profiles_vs_field_B.png` and
`profiles_vs_field_C.png` instead overlay the different magnetic fields
separately for each case. Intensity is I/I_c, with the same emergent
continuum-only intensity I_c(λ, μ); polarization is 100 Q/I, 100 U/I and
100 V/I in percent, using each run's own line intensity I. The three panels
of each map use a common color scale. Curves that agree can overlap.

The original `comparison_Q.png`, `comparison_U.png` and `comparison_V.png`
maps instead show A, B − A and C − B with a common signed color scale for
each Stokes component, divided by the common I_c, not by I. Field values on
all maps are **equally spaced samples**, not a linear field axis. In
`comparison_maxima.png`, maxima are
taken independently across the sampled wavelengths; they need not occur at
the same wavelength.

`comparison.npz` stores the absolute emergent Stokes values per Hz, the
continuum, normalized terms, axes, run order, geometry, model filename and
its SHA-256 hash. Its Stokes shape is `[run, field, IQUV, wavelength]`.

These are **conditional differences**, not a unique decomposition into
independent physical mechanisms. A includes Zeeman-related and propagation
effects; B − A includes alignment with propagation; and C − B is the
change due to precession with the other inputs held fixed. Cancellation and
magneto-optical coupling matter. This scan does not locate a height of
formation or establish universal field thresholds. The example atmosphere
has preliminary collision rates and the calculation does not update the
radiation tensors or populations self-consistently.

### Depth-dependent magnetic RF comparison

After producing a scan, use its saved data to compute the same three cases'
nodal, emergent RFs. For example, from the repository root:

```bash
python Polarization-in-spectral-lines/SolveRTE/compare_magnetic_rf.py \
  Polarization-in-spectral-lines/SolveRTE/plots_hanle_zeeman_case3_mu05/comparison.npz \
  --fields 20 100 500 --step 0.5 --angle-step 1 \
  --outdir Polarization-in-spectral-lines/SolveRTE/my_hanle_zeeman_rf
```

This can take a long time: each field and case requires perturbing every
atmospheric node. The output directory must be new, and field strengths must
be present in the input scan. The model's SHA-256 must match the scan; use
`--model` if the same model file has moved. The script checks the recomputed
unperturbed spectra against the scan before saving RF results.

Each field directory contains three maps, for perturbations in field strength,
inclination and azimuth. Each shows the A, B and C emergent Stokes profiles
above three RF rows: A, B and C. Add `--plot-differences` to also save
separate figures with B − A and C − B. Within each figure, rows for the
same Stokes component share a signed color scale. Difference figures use
their own scales, which can differ from the A/B/C figures.

To replot an existing RF file without repeating the calculations, for example:

```bash
python Polarization-in-spectral-lines/SolveRTE/compare_magnetic_rf.py \
  --plot-only Polarization-in-spectral-lines/SolveRTE/plots_hanle_zeeman_rf_case3_mu05/field20/B_20G/rf_comparison.npz \
  --plot-differences \
  --outdir Polarization-in-spectral-lines/SolveRTE/my_replotted_rf
```

The replot output directory must also be new. Omit `--plot-differences` to
produce only the A/B/C figures. The displayed height range runs from the
model bottom to 800 km, but RFs are computed and saved for **all** nodes.
The RF colors are raw Stokes derivatives divided by the fixed emergent
continuum I_c, with units per G for strength and per degree for angles. They
are **not derivatives of Q/I, U/I or V/I**, which are the percentages
shown in the profile panels.

`rf_comparison.npz` stores the three raw RF arrays, baselines, geometry,
height and wavelength grids, continuum, step sizes, and scan/model hashes.
The response shape is `[run, parameter, input node, output depth, IQUV,
wavelength, mu, phi]`; output depth has length one for emergent RFs. These are
nodal sensitivities of the discretized model, not RF densities per km.

By default the calculation also repeats the RFs at nodes closest to 200,
500 and 800 km with both steps halved. `--check-heights` changes those
sampled heights. The saved convergence arrays report, separately for each
case or difference and each parameter, the largest absolute half-step change
and largest fine-step amplitude over those nodes, Stokes components and
wavelengths, divided by I_c. These are a **sampled** convergence check,
not proof that every node has converged; compare their magnitudes rather
than interpreting ratios where the signal is near zero.

The RF differences measure changes in **sensitivity**, not signals or
formation-height boundaries. The Python functions `physical_flow` and
`magnetic_response` accept `hanle=False`; the older plotting CLI does not
expose this switch. All comparisons retain fixed populations, radiation
tensors, continuum and boundaries.

## MURaM iso-tau field distributions

The standalone script below compares field distributions from two MURaM
horizontal optical-depth slices with the same grid and simulation time:

```bash
python 1d_depth_dependent_rf/plot_muram_field_histograms.py \
  --tau-one /path/to/tau_slice_1.000.000000 \
  --tau-tenth /path/to/tau_slice_0.100.000000 \
  --outdir /path/to/new_output_directory
```

The output directory must be new. It contains a histogram figure and a JSON
summary with filenames, time, grid dimensions and field-strength quantiles.
Histograms use common bins and pixel percentages; logarithmic strength bins
show percentages per bin, not a probability density per gauss. Zero fields
are excluded from the strength and inclination plots; zero transverse fields
are excluded from the azimuth plot. Their counts are recorded in the summary.

The reader assumes little-endian float32 MURaM slice files with the first
eight variables ordered as rho, vx, vy, vz, internal energy, Bx, By, Bz;
verify this against the simulation's output configuration. The stored field
is multiplied by sqrt(4 pi) to obtain gauss. Simulation x is treated as
vertical, theta is measured from +x, and chi from +y towards +z. Confirm
the sign of the vertical axis before interpreting theta as an outward
inclination. These are area-weighted distributions on fixed optical-depth
surfaces, not line-formation-height or response-function distributions.

## Why can U and V appear?

The prescribed $\bar J^K_Q$ describe the **incident, profile-averaged
radiation field** in the vertical frame. They are inputs to the
atomic-polarization calculation, not the outgoing Stokes parameters.
The supplied example file contains only $\bar J^0_0$ and $\bar J^2_0$.
Setting the other input tensor components to zero does not require the
emitted or emergent Stokes $U$ and $V$ to be zero:

1. **U:** $\bar J^2_0$ pumps upper-level alignment. An inclined magnetic field
   breaks axial symmetry and changes that alignment through the Hanle effect.
   The emitted linear polarization can then have a U component in the chosen
   Stokes reference frame. Zeeman-induced linear polarization and
   magneto-optical coupling during propagation can also contribute. Q and U
   depend on the chosen reference direction.
2. **V:** Zeeman splitting produces different profiles for circular
   polarization components. Their emission and absorption coefficients can
   produce V, including when $\bar J^2_0=0$. Magneto-optical coupling can also
   transfer polarization between Stokes components.

The field direction is fixed in the atmospheric frame; changing $\mu$ changes
the **viewing direction**, and therefore its angle to the field. The model
holds the original tensors fixed when B changes. In particular, it does not
recompute field-induced radiation tensors from the emergent polarization.

For example, with the supplied model, a vertical 5 G field, $\mu=0.5$,
$D^{(2)}=0$ and the default Stokes reference angle, a 31-point test gives a
peak $|U/I|$ of about 0.0012%. Setting only the magneto-optical coefficients
to zero for that same formal solution reduces U to numerical roundoff. Thus
even a vertical field can generate U **during propagation** in this
calculation; that is distinct from inclined-field Hanle rotation of the local
emission. This is a model calculation, not an observational benchmark.

## Ordered calculation

1. **Choose the model and calculation options.**

   `main()` parses the options and calls `read_model()` and `resolve_model()`
   from [`plot_model_file.py`](../Polarization-in-spectral-lines/SolveRTE/plot_model_file.py).
   The default input is
   [`sr4607_falc_Jbar_anisotropy.txt`](../Polarization-in-spectral-lines/SolveRTE/sr4607_falc_Jbar_anisotropy.txt),
   a static, unmagnetized FALC/Lightweaver model. Rows run from the top
   downward. Its header describes the quantities and notes that the
   collisional rates are preliminary.

   The columns used here include height, temperature, $n_l$, $n_u$,
   $\bar J^0_0$, $\bar J^2_0$, $C_{ul}$ and the Voigt damping parameter.
   `log_tau_line` is **total vertical line-center optical depth**, including
   continuum, not line-only optical depth. `log_tau500` is used for a printed
   continuum comparison, not as the transfer optical-depth scale in this
   workflow.

   The file gives populations in m$^{-3}$ and radiation tensors in
   W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$. The code converts them to cm$^{-3}$ and
   erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$, respectively.

2. **Construct the line and Doppler widths.**

   `model_parameters()` reads $\lambda_0$, $A_{ul}$ and the radiative
   broadening rate from the header. It constructs `LineModel` from
   [`atmosphere.py`](../Polarization-in-spectral-lines/SolveRTE/atmosphere.py)
   for the $J_l=0\rightarrow J_u=1$ normal triplet, with upper and lower
   Landé factors set to 1. The input file's `g_l=1, g_u=3` are **statistical
   weights**, not those Landé factors.

   The function infers microturbulent velocity from the tabulated damping
   parameter and broadening rates. `LineModel.doppler_width()` then evaluates
   the depth-dependent thermal-plus-microturbulent Doppler width:

   $$
   \Delta\nu_D(z)={\nu_0\over c}
      \sqrt{{2kT(z)\over m}+v_\mathrm{turb}^2(z)},\qquad
   \Delta\lambda_D(z)={\lambda_0\over\nu_0}\Delta\nu_D(z).
   $$

   The tabulated `Q_elast` participates in the broadening calculation; it is
   **not** substituted for the separate depolarization rate $D^{(2)}$.

3. **Construct the wavelength and ray grids.**

   `wavelength_grid()` creates an increasing, equally spaced vacuum-wavelength
   grid. By default it spans 12 reference Doppler widths on each side of line
   center with 241 points. The reference width is the smallest local
   $\Delta\lambda_D$. `--lambda-range-nm` can instead set the endpoints.
   The code also calculates $\nu=c/\lambda$ and frequency offsets
   $\nu-\nu_0$.

   `--mu` selects outward rays, with $\mu=\cos\theta$ measured from the
   outward vertical. The default rays are 0.01, 0.05, 0.1, 0.33, 0.5, 0.75 and 1.0.
   This workflow sets the observer azimuth to zero: the rays
   lie in the x-z plane. $\mu=1$ is vertical; $\mu=0.5$ is 60 degrees from
   vertical. The constant Cartesian field is specified independently by
   `--b-field BX BY BZ` in gauss. Positive z points outward.

4. **Infer the static continuum from line-center optical depth.**

   Unless `--line-only` is selected, `continuum_from_line_center()` converts
   the tabulated $\log\tau_\mathrm{line}$ to $\tau$ and reconstructs the
   nodal total line-center opacity using the tabulated trapezoidal integration
   convention and top half-cell. It calls `build_grid()` for the **zero-field,
   static, population-based** line-center opacity and subtracts that opacity
   from the reconstructed total:

   $$
   \chi_c(z)\approx\chi_\mathrm{total}(\lambda_0,z)
                      -\chi_\mathrm{line}(\lambda_0,z;B=0).
   $$

   The remainder is treated as gray, unpolarized, thermal continuum. This
   reconstruction is held fixed when the field or velocity is changed; it is
   not an independently supplied continuum opacity. Inverting tabulated
   optical depths can amplify rounding errors, and negative inferred
   continuua are rejected. The printed comparison with a `tau500`-based
   estimate is a comparison of approximations, not an accuracy guarantee.

5. **Create the atmosphere, line state and prescribed tensors.**

   `physical_flow()` creates `Atmosphere1D`, `LineState` and `Grid` from
   [`atmosphere.py`](../Polarization-in-spectral-lines/SolveRTE/atmosphere.py).
   It supplies depth-dependent $T$, $n_l$, $n_u$, $C_{ul}$ and damping, the
   inferred $\chi_c$, and the selected field, velocity and $D^{(2)}$.
   At the command line the field, vertical velocity and $D^{(2)}$ are
   constant with depth. The Python `physical_flow()` API also accepts
   depth-dependent B, unresolved-field strength and $D^{(2)}$ arrays.

   `radiation_tensors_from_model()` in `plot_model_file.py` builds the
   `[depth, K, Q+2]` array passed to `Grid.set_JKQ()`. `Jbar00` and `Jbar20`
   are required. The four additional columns below are optional, real-valued
   numbers in the same units as `Jbar00` and `Jbar20`:

   | Column | Vertical-frame component |
   | --- | --- |
   | `Jbar21_re` | $\operatorname{Re}\bar J^2_1$ |
   | `Jbar21_im` | $\operatorname{Im}\bar J^2_1$ |
   | `Jbar22_re` | $\operatorname{Re}\bar J^2_2$ |
   | `Jbar22_im` | $\operatorname{Im}\bar J^2_2$ |

   Add any desired column names to the existing `# height_km ...` header
   line and add the corresponding values to **every** data row in the same
   order. Each omitted real or imaginary column is independently zero.
   The code constructs
   $\bar J^2_1=\texttt{Jbar21_re}+i\,\texttt{Jbar21_im}$ and similarly for
   $\bar J^2_2$, then fills the negative-Q components using
   $\bar J^2_{-Q}=(-1)^Q(\bar J^2_Q)^*$. Unsupported `Jbar` column names
   are rejected, rather than silently ignored. The phase convention is
   $\bar J^K_Q=\oint (d\Omega/4\pi)\sum_i \mathcal T^K_Q(i,\boldsymbol\Omega)\,S_i$
   (LL04 Eq. 5.157), with the profile average, as computed by
   `grid_tensors.jkq_from_stokes()`.

   Thus the input comprises six independent **real numbers**: two real
   $Q=0$ components and the real and imaginary parts for $Q=1,2$. Rank-1
   radiation moments are not included. The supplied example file has no
   optional columns, so its original zero values are unchanged. These
   moments and the populations are held fixed, not updated from the
   calculated Stokes profiles. Non-axisymmetric prescribed moments can be
   used, but the atmosphere and transfer calculation remain 1D.

6. **Calculate the reduced wavelength at every depth and ray.**

   `Atmosphere1D.projected_velocity()` computes $\mathbf v\cdot\hat{\mathbf n}$.
   The script's positive vertical velocity is outward, so for a ray directed
   toward the observer the nonrelativistic coordinate is

   $$
   x(z,\lambda,\mu)=
   {\lambda-\lambda_0[1-v_\mathrm{proj}(z,\mu)/c]\over\Delta\lambda_D(z)}.
   $$

   `physical_flow()` returns `x` with shape `[depth, wavelength, mu, 1]`.
   The final axis is the single observer azimuth. The opacity routine
   independently evaluates the same wavelength-coordinate profile at each
   depth and ray.

7. **Rotate the radiation anisotropy and calculate the Hanle response.**

   `fill_grid()` and `_grid_coefficients()` in
   [`grid_opacity.py`](../Polarization-in-spectral-lines/SolveRTE/grid_opacity.py)
   evaluate the coefficients at each depth. `Atmosphere1D.magnetic_angles()`
   converts B to a strength, inclination from +z and azimuth from +x toward
   +y. `magnetic_frame_geometry()` also expresses each viewing ray in the
   magnetic frame.

   `rho2_magnetic()` uses a Wigner rotation to express the rank-2 radiation
   tensor in that frame. Even if only $\bar J^2_0$ was supplied in the
   vertical frame, a tilted-frame representation can have multiple
   $\bar J^2_Q$ components. It then applies the two-level Hanle and
   collisional response:

   $$
   R^2_Q={\big[(\mathsf D^{\mathsf T} \bar J^2)_Q\big]^*
     \over 1+(C_{ul}+D^{(2)})/A_{ul}+iQH_u},\qquad
   H_u={2\pi\,\nu_\mathrm{Larmor}\,g_u B\over A_{ul}}.
   $$

   Here $\mathsf D=\mathsf D^2(\chi_B,\theta_B,0)$, so
   $(\mathsf D^{\mathsf T}\bar J^2)_Q$ is the radiation tensor in the magnetic
   frame. The complex conjugate arises because the upper-level coherence
   $\rho^2_Q$ is pumped by $(-1)^Q\bar J^2_{-Q}=(\bar J^2_Q)^*$.
   Also, $\nu_\mathrm{Larmor}=1.3996\times10^6$ Hz/G. The variable called
   `rho2` in the code is a **source-unit response**, not the physical
   population-normalized density matrix on its own. Inclination, Hanle
   precession and collisions affect the resulting alignment and coherences.
   The command-line `--d2` takes s$^{-1}$; equivalently
   $\delta^{(2)}=D^{(2)}/A_{ul}$. Its default is zero.

8. **Compute Zeeman profiles and local coefficients.**

   `point_emission_and_propagation()` calls `phi_table()` and
   `phi_table_disp()` for each depth and ray. These use the complex Voigt
   function from [`line_profiles.py`](../Polarization-in-spectral-lines/SolveRTE/line_profiles.py),
   shifted for the three Zeeman components, and Wigner coefficients to
   construct generalized absorption and dispersion profiles. The angular
   tensors come from `tensor_basis_angles()` in
   [`grid_tensors.py`](../Polarization-in-spectral-lines/SolveRTE/grid_tensors.py).

   In the population branch used by this workflow:

   - The line propagation amplitude uses the population difference
     $n_l-(g_l/g_u)n_u$, with $g_l/g_u=1/3$ here, for the scalar
     stimulated-emission correction.
   - Isotropic spontaneous emission is set by $n_uA_{ul}$. For the
     **zero-field isotropic line-only** limit, the scalar source is
     $S_L=n_u A_{ul}/(n_l B_{lu}-n_u B_{ul})$, using the code's Einstein
     and intensity convention.
   - The aligned-emission contribution is pumped by $n_l\bar J^2_Q$ and
     modified by the response in step 7. It does not use a thermal
     stimulated factor.
   - The supplied $\bar J^0_0$ is stored, but does **not** directly determine
     isotropic emission in this population-based branch; $n_u$ does. The
     tabulated `epsilon` is not used to blend this branch's source with
     $\bar J^0_0$ and the Planck function.

   The routine rotates Q/U-related quantities back to the vertical-frame
   Stokes reference and adds $\chi_c$ to $\eta_I$ and
   $\chi_c B_\nu(T)$ to $j_I$. Continuum emission uses the Planck function
   at each grid frequency; the population line source uses $\nu_0$.

   `fill_grid()` stores `grid.emis` with shape
   `[depth, 4, wavelength, mu, 1]`, ordered $(j_I,j_Q,j_U,j_V)$, and
   `grid.eta` with shape `[depth, 7, wavelength, mu, 1]`, ordered
   $(\eta_I,\eta_Q,\eta_U,\eta_V,\rho_Q,\rho_U,\rho_V)$.
   The last three $\rho$ values are magneto-optical propagation coefficients,
   not the atomic `rho2` of step 7.

9. **Optionally average over an unresolved field.**

   If `--b-unres` is nonzero, `total_field_samples()` constructs fields
   $\mathbf B_\mathrm{resolved}+B_\mathrm{unres}\hat{\mathbf n}$ with
   isotropically distributed directions. `point_emission_and_propagation_unresolved()`
   averages the local emission and propagation coefficients over those
   directions before solving transfer. This is a microstructured-field
   approximation, not an average of independently emergent spectra.
   `--n-theta` and `--n-chi` control angular quadrature; check convergence,
   particularly for strong comparable resolved and unresolved fields.

10. **Build optical depths and solve the transfer equation.**

    The returned diagnostic `tau` integrates the computed $\eta_I$ over
    vertical depth for each wavelength and ray using `cumulative_tau()`,
    including a top half-cell offset. With a magnetic field it can depend on
    viewing direction. For a ray, a cell's optical-depth increment is divided
    by $|\mu|$.

    With `--solver delo`, `solve_delo()` and `delo_polarized_ray()` in
    [`formal_solver.py`](../Polarization-in-spectral-lines/SolveRTE/formal_solver.py)
    solve the coupled equation along each ray:

    $$
    {d\mathbf I\over ds}=\mathbf j-\mathsf K\mathbf I,\qquad
    \mathbf I=(I,Q,U,V)^T,
    $$

    $$
    \mathsf K=
    \begin{pmatrix}
    \eta_I&\eta_Q&\eta_U&\eta_V\\
    \eta_Q&\eta_I&\rho_V&-\rho_U\\
    \eta_U&-\rho_V&\eta_I&\rho_Q\\
    \eta_V&\rho_U&-\rho_Q&\eta_I
    \end{pmatrix}.
    $$

    The solver uses trapezoidal $\eta_I$ cell optical depths and a DELO-linear
    interpolation of the effective source. It sweeps upward from an
    unpolarized Planck-function bottom boundary to the top grid point.
    No transfer is solved through the added top half-cell.

    `physical_flow()` also returns `source=j[:3]/eta_I` for inspection.
    In polarized transfer this is **not** generally $\mathsf K^{-1}\mathbf j$,
    nor are the individual Stokes equations independent. The default
    `--solver sc` instead solves separate I/Q/U scalar short-characteristic
    equations and cannot be used with a nonzero resolved or unresolved field.

11. **Extract and plot the emergent spectra.**

    `plot_spectra()` takes the Stokes vector at top depth index 0. For DELO
    it plots I and percentages $100Q/I$, $100U/I$ and $100V/I$ for each
    selected $\mu$. `--spectral-axis wavelength`, `frequency`, or `both`
    (the default) selects the horizontal spectral coordinate. Frequency is
    absolute $\nu$ in GHz; wavelength is in nm. The wavelength grid is still
    used for the calculation and frequency is its conversion $\nu=c/\lambda$;
    neither plot uses the depth-dependent reduced coordinate $x$.
    Spectral ticks show deviations from the additive offset beside the axis.
    Add that offset to a tick label to obtain the absolute frequency or
    wavelength.
    For display only, $|100V/I|<10^{-15}$ percent is plotted as zero; the
    computed Stokes vector is not altered.
    Frequency plots use $I_\nu$ per Hz;
    wavelength plots convert to $I_\lambda$ per nm. Filenames and titles
    include resolved field strength and angles; azimuth is undefined for a
    vertical field and both angles are undefined for a zero field.

    The returned `stokes` array has shape
    `[depth, 4, wavelength, mu, 1]` for DELO. For scalar short
    characteristics it has three Stokes components; the plot displays V as
    zero in that case, rather than calculating polarized V.

    The separate `plot_model_file.py` script accepts the same
    `--spectral-axis` option, including for comparison and all-$\mu$
    spectra. It solves on a frequency grid and converts it to wavelength
    for wavelength-axis plots. Its intensity remains $I_\nu$ per Hz on
    either axis. Plots against height or optical depth keep those axes.
    Existing files in an output directory are not removed, so use a new
    directory if you do not want older Doppler-axis plots mixed with the new
    output.

## Example

From the repository root, a 5 G outward vertical field and
$D^{(2)}=0.1A_{ul}=2.0099\times10^7$ s$^{-1}$ for the supplied line:

```bash
python Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py \
  --solver delo --b-field 0 0 5 --d2 2.0099e7 \
  --outdir Polarization-in-spectral-lines/SolveRTE/plots_magnetic
```

Changing the field alone keeps the input moments, populations and inferred
static continuum fixed. Varying `--d2` changes the assumed elastic
depolarization; the file's broadening rate is not a measurement of D2.

## Magnetic response functions

The optional `--rf-depth` computes responses to the three Cartesian magnetic
field components at selected **zero-based depth nodes**, with index 0 at the
top. For example:

```bash
python Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py \
  --solver delo --b-field 40 25 30 --mu 0.5 \
  --rf-depth 20 40 --rf-step 0.01 --rf-propagation-maps \
  --outdir Polarization-in-spectral-lines/SolveRTE/plots_magnetic_rf
```

For wavelength–height maps at all nodes without storing the response at
every output depth or creating individual plots for every node:

```bash
python Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py \
  --solver delo --b-field 40 25 30 --mu 0.5 \
  --rf-depth all --rf-step 0.1 --rf-emergent-only --rf-maps-only --rf-npz-parameters \
  --rf-show-stokes --rf-continuum-normalized \
  --outdir Polarization-in-spectral-lines/SolveRTE/plots_magnetic_rf_all
```

Choose `--rf-step` by checking convergence for the model and depths of
interest; 0.1 G is an example, not a universally validated choice.

For each selected node and field component, the code computes two complete
DELO formal solutions at `B +/- rf_step`, with only that node perturbed. It
divides their difference by `2 * rf_step`. Both emission and all propagation
coefficients change, including the optical-depth increments. The atmospheric
structure, J tensors, populations, continuum opacity and boundary conditions
are fixed: this is a **partial response of the fixed-input forward model**, not
a response including NLTE feedback. An unresolved field is averaged within
each forward calculation using the selected quadrature.

The default output `magnetic_response.npz` contains `response` in CGS Stokes units
per gauss, with axes `[Bx/By/Bz, perturbed_node, output_node, I/Q/U/V,
wavelength, mu, phi]`. `depth_indices` maps the second axis to the model;
`stokes` is the unperturbed result and `height_km`, `wavelength_cm`, `mu`,
field and calculation options accompany it. `output_depth_indices` maps the
output-node axis to the model. With `--rf-emergent-only`, that axis contains
only index 0 while `stokes` retains the full unperturbed depth grid.
The derivative is with respect
to a **nodal field value**, not a response density per unit height or optical
depth; it depends on the chosen depth discretization.

Add `--rf-per-km` to save and plot an approximate response density per km
instead of the default nodal RF. This divides each nodal RF by its
trapezoidal height weight: half the distance between its two neighbors for
an interior node, or half the adjacent interval at either endpoint. The
weights always use the full model height grid, even when only some
`--rf-depth` nodes are selected. For example:

```bash
python Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py \
  --solver delo --b-field 0 0 5 --mu 0.5 \
  --rf-depth all --rf-step 0.2 --rf-emergent-only --rf-maps-only \
  --rf-npz-parameters --rf-per-km \
  --outdir Polarization-in-spectral-lines/SolveRTE/plots_magnetic_rf_all
```

In the NPZ, `response_normalization` is `nodal` or `per_km`; the latter
has CGS Stokes units per gauss per km. The `stokes` array is unchanged.
For a small nodal field change, sum nodal RF times the change, or equivalently
sum the per-km RF times the change **and** the corresponding height weight.
The per-km result is a grid-based density estimate, not a separately computed
continuous kernel; test depth-grid convergence. It does not add NLTE feedback
or remove the fixed-input model's limitations.

Per-km RF files have a `_per_km` suffix before the extension, including
`magnetic_response_per_km.npz` and parameterized NPZ and plot names. Thus
they do not overwrite nodal RF files, though existing overwrite rules still
apply within each normalization. The ordinary emergent spectrum plots are
unchanged and can still be overwritten.

With `--rf-npz-parameters`, the NPZ filename includes the field components
and finite-difference step, for example
`magnetic_response_Bx_0.0_By_0.0_Bz_5.0_step_0.1.npz`. This option refuses
to overwrite an existing NPZ with the same name. The filename does not
include other options such as viewing angle, model, or selected depths, so
use a different output directory if those differ but the field and step do
not. Without this option, the fixed `magnetic_response.npz` name retains its
previous overwrite behavior.

The `rf_map_Bx_...png`, `rf_map_By_...png` and `rf_map_Bz_...png` files show
the emergent responses at output node 0. Their filenames include the constant
field components and finite-difference step in gauss, for example
`rf_map_Bx_Bx_40.0_By_25.0_Bz_30.0_step_0.1.png`. Changing those values
produces distinct map files. Other options, such as the viewing angle,
model or wavelength grid, are not included in the map filenames. Per-node
plot filenames can also be overwritten within the same normalization; use
separate output directories to preserve runs that differ in those options.

Each panel represents one Stokes component:
the horizontal axis is absolute wavelength in nm, the vertical axis is the
height of the **perturbed node**, and color gives the signed absolute
response in W m$^{-2}$ nm$^{-1}$ sr$^{-1}$ G$^{-1}$ (also per km with
`--rf-per-km`). Each panel has its
own symmetric color scale. If not all heights are selected, gray bands mark
uncomputed nodes, not zero response; explicit `--rf-depth` selections do not
interpolate missing heights. The ray is the one closest to `mu=0.5`.

RF maps show heights from the model's lowest height up to 800 km, or to the
top of the model if it is lower. This only changes the plotted axis limits;
it does not mask or modify the calculated responses. Use `--rf-depth all`
to compute emergent responses at every perturbed node rather than leaving
uncomputed nodes gray. Add `--rf-show-stokes` to place the four
unperturbed emergent Stokes profiles above their corresponding map columns.
They match the wavelength spectrum plot: I in SI units per nm, and Q/I,
U/I and V/I in percent. All requested rays appear in the profiles, while
the maps show the ray closest to `mu=0.5`, as stated in the map title.
This also works for propagation maps: the profiles are still emergent
profiles, not profiles at the perturbed or displayed output heights.

Add `--rf-continuum-normalized` to express map colors as
$(1/I_c(\lambda,\mu))\,\partial S/\partial p$, where $S$ is I, Q, U or V
and $p$ is the perturbed field component. The continuum reference is the
emergent intensity from a separate continuum-only linear formal solution
using the inferred gray thermal continuum, the same temperatures, lower
boundary and ray; it varies with wavelength and is held fixed across all
perturbations and output heights. This is not a derivative of Q/I, U/I or
V/I. Colors have units of inverse gauss (inverse degree for spherical
angular parameters), and additionally inverse km with `--rf-per-km`.
This option does not change the quantities shown in the profiles.

Normalization changes only map display, not the NPZ `response` or `stokes`
arrays or the per-node line plots. The reference is included in the NPZ as
`continuum_intensity_nu` in CGS per Hz, with axes `[wavelength, mu]`.
The inferred continuum is used as the reference even with `--line-only`,
which omits it from the line calculation. The map filenames acquire
`_continuum` and/or `_profiles` suffixes so these choices do not overwrite
the corresponding ordinary maps. Other filename overwrite limitations
still apply.

For every selected node, `rf_propagation_depthINDEX.png` shows the four
Stokes responses against output height at the wavelength closest to line
center. `rf_emergent_depthINDEX.png` shows the emergent spectral responses
in SI intensity per nm per gauss; the propagation plots use per Hz per
gauss. Both use the ray closest to `mu=0.5` and show absolute, not fractional,
Stokes responses; `--rf-per-km` adds per km to these units. The dashed line in the height plot marks the perturbed
node. `--rf-maps-only` skips both kinds of per-node plot;
`--rf-emergent-only` also omits propagation plots because those output depths
were not stored. Only rays directed away from the perturbation carry its
influence, apart from the two cells adjacent to a node.

With `--rf-propagation-maps`, each selected node also gets a
`rf_propagation_map_depthINDEX.png`: wavelength is on the x-axis, **output
height** is on the y-axis, and the dashed line marks the fixed perturbation
height. The three rows correspond to Bx, By and Bz, and the four columns to
I, Q, U and V. Color shows the signed absolute response per nm per gauss
(also per km with `--rf-per-km`),
with an independent symmetric scale in each panel. These maps require the
full-depth response and cannot be used with `--rf-emergent-only`.
`--rf-output-height-range-km MIN MAX` optionally zooms their vertical axes;
it overrides the 800 km default for propagation maps only. The color scales
still use all output heights. Use a separate output
directory to preserve existing maps when changing the zoom.

The result requires six additional full solves per selected node and its
memory grows with the number of input nodes, stored output nodes, wavelengths
and rays. `--rf-emergent-only` reduces stored RF memory but does not reduce
the number of full forward solves. Start with a few nodes. Repeat with smaller and larger `--rf-step`
and check convergence: too large a step is nonlinear, while too small a step
amplifies roundoff. Refining the depth grid also changes the nodal
perturbation's spatial support and therefore the numerical RF.

## Scope and limitations

- The input populations are from a multilevel NLTE calculation, but the
  magnetic alignment is a **two-level approximation**, not a self-consistent
  polarized multilevel solution. Other transitions' alignment pumping and
  relaxation are omitted.
- Stimulated emission is included as a population correction to opacity, but
  its effects on upper-level alignment and polarized propagation are neglected.
  The input moments also remain fixed when Zeeman splitting or velocity would
  change profile-weighted pumping.
- The gray thermal continuum treats all inferred background opacity,
  including any scattering contribution, as thermal emission. The
  line-center-opacity inversion is sensitive to rounding.
- The input file flags preliminary, uncertain collisional rates. Results are
  therefore model-dependent; agreement with a plot is not validation of the
  approximation or of the rates.
- The formal solver synthesizes spectra for fixed coefficients. The optional
  magnetic RFs recompute those coefficients but do not update populations,
  radiation moments or the continuum.
