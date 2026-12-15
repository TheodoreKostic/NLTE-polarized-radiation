"""Compute and plot emergent spectra starting from a wavelength grid.

Run: python plot_physical_flow.py [model.txt] [--solver delo]
Use --help for wavelength-grid, velocity, and output options.

The grid is linear in vacuum wavelength; --lambda-range-nm MIN MAX sets its
endpoints. Otherwise it spans +/- --extent minimum local Doppler widths about
line center. --spectral-axis selects absolute frequency, wavelength, or both
(default) for spectral plots. Wavelength plots show I_lambda per nm; frequency
plots show I_nu per Hz. Q/I and U/I are percentages in all plots.
Plotted V/I values with magnitude below 1e-15 percent are shown as zero;
the calculated Stokes vector is unchanged.
Plot filenames and titles also show the resolved field strength, inclination
from the outward vertical, and azimuth from +x towards +y, in degrees. The
azimuth is undefined for a vertical field; both angles are undefined at B=0.

This is a fixed-source calculation using Jbar00, Jbar20 and optional Jbar21
and Jbar22 components from the model, not a self-consistent NLTE calculation.
The optional columns Jbar21_re, Jbar21_im, Jbar22_re, Jbar22_im are in the
same units and vertical frame as Jbar00 and Jbar20; omitted columns are zero.
The default scalar solver treats Stokes
components independently; --solver delo uses the polarized DELO-linear solver
and propagates all four Stokes components with the full propagation matrix.
The file supplies populations. A fixed-population two-level approximation uses
the prescribed rank-2 moments to pump upper-level alignment, with Hanle relaxation by A_ul, C_ul and
the supplied D2. Jbar00 does not directly set emission in this population-based
branch: n_upper sets isotropic emission. It neglects stimulated-emission effects on alignment and
polarized propagation, and alignment pumping or relaxation by other transitions.
The supplied example moments are from an unmagnetized model; prescribed moments
remain fixed with B.
The rank-2 population emissivity no longer uses a thermal stimulated factor,
including at B = 0. Zeeman changes to the profile-weighted pumping are neglected.
--b-field BX BY BZ sets a constant Cartesian field in gauss, with z outward;
--b-spherical B THETA CHI uses strength in gauss and angles in degrees:
theta is measured from +z and chi from +x towards +y.
--b-unres sets the strength of an isotropic, microstructured component added to
that field. --d2 sets the elastic depolarization rate in s^-1 (default zero);
Q_elast is a broadening rate and is not used as D2. Nonzero fields require DELO.
The bulk velocity is a constant vertical velocity using a nonrelativistic Doppler shift. By
default the total line-center optical depth is taken from log_tau_line. A gray,
thermal continuum is inferred by subtracting the population-based line opacity
from the reconstructed line-center opacity. This assumes all residual opacity
is continuum and treats scattering as thermal emission. The inversion is
sensitive to rounding of the tabulated optical depths. --line-only omits this
continuum. The continuum thermal emission and lower boundary use the Planck
function at each wavelength; the line source function uses nu0. A nonzero
velocity does not update the prescribed JKQ or inferred static continuum.
With --rf-depth, centered full-DELO differences show how a perturbation of
each Cartesian B component at selected depth nodes affects Stokes at every
depth. The populations, radiation tensors, continuum and boundaries stay fixed.
With --b-spherical, RFs instead use strength, inclination and azimuth; angular
derivatives are per degree. Supplied angles define paths at coordinate singularities.
"""
import argparse
import os

import numpy as np

from atmosphere import AMU, C_LIGHT, K_B, Atmosphere1D, Grid, LineModel, LineState
from formal_solver import solve_delo, solve_short_characteristics, solve_unpolarized_transfer
from grid_opacity import fill_grid, planck
from plot_model_file import (
    DEFAULT_MODEL, M3_TO_CM3, W_TO_CGS, build_grid, continuum_from_tau500, cumulative_tau,
    format_spectral_axis, header_value, plt, radiation_tensors_from_model, read_model,
    resolve_model, stokes_percent,
)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots_physical_flow")


def model_parameters(col, header, mass):
    """Derive line and microturbulence from the model; v_turb has shape [depth]."""
    lam0 = header_value(header, r"lambda0\s*=\s*([0-9.eE+-]+)\s*nm", None, "lambda0") * 1e-7
    a_ul = header_value(header, r"A_ul\s*=\s*([0-9.eE+-]+)", None, "A_ul")
    gamma_rad = header_value(header, r"Gamma_rad\s*=\s*([0-9.eE+-]+)", None, "Gamma_rad")
    line = LineModel(C_LIGHT / lam0, a_ul, 1.0, 1.0, 1, 0, mass)
    q_elast = col.get("Q_elast", np.zeros_like(col["T_K"]))
    v_d2 = ((gamma_rad + q_elast) * lam0 / (4 * np.pi * col["a_damp"])) ** 2
    v_turb2 = v_d2 - 2 * K_B * col["T_K"] / (mass * AMU)
    if np.any(v_turb2 < -1e-3 * v_d2):
        raise ValueError("a_damp implies a Doppler width below the thermal one; check --mass")
    return line, np.sqrt(np.maximum(v_turb2, 0.0))


def wavelength_grid(line, delta_nu_D, n_lambda, extent, limits_nm):
    """Return increasing wavelengths [cm] and the reference width [cm]."""
    if n_lambda < 3 or n_lambda % 2 == 0:
        raise ValueError("--n-lambda must be odd and at least 3")
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("--extent must be finite and positive")
    delta_lambda_ref = line.lambda0 * np.min(delta_nu_D) / line.nu0
    if limits_nm is None:
        limits = np.array([line.lambda0 - extent * delta_lambda_ref,
                           line.lambda0 + extent * delta_lambda_ref])
    else:
        limits = np.asarray(limits_nm) * 1e-7
    if not np.all(np.isfinite(limits)) or limits[0] <= 0 or limits[0] >= limits[1]:
        raise ValueError("wavelength limits must be finite, positive, and increasing")
    return np.linspace(*limits, n_lambda), delta_lambda_ref


def continuum_from_line_center(col, line, v_turb):
    """Reconstruct nodal gray continuum from total line-center optical depth."""
    if "log_tau_line" not in col or "n_upper" not in col:
        raise ValueError("model must contain log_tau_line and n_upper")
    total_tau = 10.0 ** col["log_tau_line"]
    dz = -np.diff(col["height_km"] * 1e5)
    if (not np.all(np.isfinite(total_tau)) or np.any(total_tau <= 0)
            or np.any(np.diff(total_tau) <= 0) or np.any(dz <= 0)):
        raise ValueError("line-center optical depth must be finite, positive, and strictly increasing")
    grid = build_grid(col, line, v_turb, np.array([1.]), np.array([0.]),
                      np.array([1.]), np.zeros(len(total_tau)), 0., use_populations=True)
    total_chi = np.empty_like(total_tau)
    total_chi[0] = 2 * total_tau[0] / dz[0]
    for k in range(len(dz)):
        total_chi[k + 1] = 2 * (total_tau[k + 1] - total_tau[k]) / dz[k] - total_chi[k]
    chi_c = total_chi - grid.eta[:, 0, 0, 0, 0]
    if not np.all(np.isfinite(chi_c)) or np.any(chi_c < 0):
        raise ValueError("line-center optical depths imply negative or nonfinite continuum opacity; "
                         "the tabulated depths may be too rounded or inconsistent with the line model")
    return chi_c


def emergent_continuum_intensity(col, line, v_turb, wavelength, mu):
    """Solve the inferred gray thermal continuum alone, returning I_nu [wavelength, mu]."""
    wavelength = np.asarray(wavelength, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if np.any(mu <= 0):
        raise ValueError("continuum normalization requires outward rays")
    chi_c = continuum_from_line_center(col, line, v_turb)
    n, nw, nr = len(chi_c), len(wavelength), len(mu)
    tau = cumulative_tau(chi_c[:, None], -np.diff(col["height_km"] * 1e5))
    tau = np.broadcast_to(tau, (n, nw))
    source = np.zeros((n, 3, nw, nr, 1))
    source[:, 0] = planck(C_LIGHT / wavelength, col["T_K"][:, None])[:, :, None, None]
    boundary = np.zeros((3, nw, nr, 1))
    bottom = boundary.copy()
    bottom[0] = planck(C_LIGHT / wavelength, col["T_K"][-1])[:, None, None]
    result = solve_unpolarized_transfer(source, tau, mu, boundary, bottom)[0, 0, :, :, 0]
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("continuum normalization requires finite positive emergent continuum intensity")
    return result


def physical_flow(col, line, v_turb, wavelength, mu, v_z=0.0, continuum=True, gamma=0.0,
                  solver="sc", B=None, B_unres: float | np.ndarray = 0.0,
                  D2: float | np.ndarray = 0.0, n_theta=8, n_chi=8, hanle=True):
    """Return frequency offsets, reduced x, source, optical depth, and Stokes.

    Wavelength [NL] is in cm; mu [Nmu] contains outward ray cosines.
    x and tau are [ND, NL, Nmu, 1]; source is [ND, 3, NL, Nmu, 1].
    Stokes is [ND, 3, NL, Nmu, 1] for solver="sc" and
    [ND, 4, NL, Nmu, 1] for solver="delo". Radiation quantities are per Hz in CGS.
    v_z is in cm/s; positive is upward. The last dimension is azimuth.
    B is a Cartesian field in gauss, either [3] or [ND, 3]. B_unres [G] and
    D2 [s^-1] are scalars or [ND]; the unresolved direction quadrature is
    n_theta by n_chi. Nonzero fields require solver="delo".
    hanle=False is a diagnostic that suppresses precession without suppressing Zeeman splitting.
    With polarized propagation, source is j[:3]/eta_I, not K^-1 j.
    The tabulated half-cell is included in tau, but the boundary of the formal
    solution is at the top grid point; no transfer through that half-cell is solved.
    """
    wavelength = np.asarray(wavelength, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if (wavelength.ndim != 1 or len(wavelength) < 3
            or not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0)
            or np.any(np.diff(wavelength) <= 0)):
        raise ValueError("wavelength must be a positive, strictly increasing grid of at least 3 points")
    if mu.ndim != 1 or not len(mu) or not np.all(np.isfinite(mu)) or np.any((mu <= 0) | (mu > 1)):
        raise ValueError("mu must contain finite outward cosines in (0, 1]")
    if not np.isfinite(v_z) or abs(v_z) >= C_LIGHT:
        raise ValueError("v_z must be finite and have magnitude below the speed of light")
    if solver not in ("sc", "delo"):
        raise ValueError("solver must be 'sc' or 'delo'")

    n = len(col["height_km"])
    if "n_upper" not in col:
        raise ValueError("model must contain n_upper")
    B = np.zeros((n, 3)) if B is None else np.asarray(B, dtype=float)
    if B.shape == (3,):
        B = np.broadcast_to(B, (n, 3))
    B_unres = np.broadcast_to(np.asarray(B_unres, dtype=float), (n,))
    D2 = np.broadcast_to(np.asarray(D2, dtype=float), (n,))
    if not isinstance(n_theta, int) or not isinstance(n_chi, int) or n_theta < 1 or n_chi < 1:
        raise ValueError("n_theta and n_chi must be positive integers")
    if solver != "delo" and (np.any(B != 0) or np.any(B_unres != 0)):
        raise ValueError("nonzero magnetic fields require solver='delo'")
    chi_c = continuum_from_line_center(col, line, v_turb) if continuum else np.zeros(n)
    atm = Atmosphere1D(z=col["height_km"] * 1e5, T=col["T_K"],
                       v_z=np.full(n, v_z), B=B, B_unres=B_unres,
                       v_turb=v_turb, chi_c=chi_c)
    state = LineState(atm, line, col["n_lower"] * M3_TO_CM3, col["C_ul"],
                      D2, a=col["a_damp"], n_u=col["n_upper"] * M3_TO_CM3)

    # Wavelength increases, so the corresponding frequency-offset grid decreases.
    # Frequency weights are positive trapezoidal widths; prescribed JKQ means
    # they are not used in this fixed-source calculation.
    nu = C_LIGHT / wavelength - line.nu0  # [NL], Hz
    dnu = -np.diff(nu)
    w_nu = np.empty_like(nu)
    w_nu[0], w_nu[-1] = dnu[0] / 2, dnu[-1] / 2
    w_nu[1:-1] = (dnu[:-1] + dnu[1:]) / 2
    grid = Grid(atm, line, state, mu, np.full(len(mu), 2 / len(mu)),
                np.zeros(1), np.array([2 * np.pi]), nu, w_nu).allocate()
    grid.set_JKQ(radiation_tensors_from_model(col))

    # Positive projected velocity is toward the observer; recession is -v_proj.
    v_proj = atm.projected_velocity(mu, grid.phi)  # [ND, Nmu, 1]
    delta_lambda = line.lambda0 * state.delta_nu_D / line.nu0
    x = (wavelength[None, :, None, None]
         - line.lambda0 * (1 - v_proj[:, None] / C_LIGHT))
    x = x / delta_lambda[:, None, None, None]  # [ND, NL, Nmu, 1]
    fill_grid(grid, gamma=gamma, n_theta=n_theta, n_chi=n_chi, wavelength_profile=True, hanle=hanle)

    # eta_I is [ND, NL, Nmu, 1], j and S are [ND, 3, NL, Nmu, 1].
    eta_i = grid.eta[:, 0]
    if not np.all(np.isfinite(eta_i)) or np.any(eta_i <= 0):
        raise ValueError("total opacity must be finite and positive at every grid point")
    source = grid.emis[:, :3] / eta_i[:, None]
    # Integrate vertical opacity separately for each ray; the solver divides
    # each optical-depth increment by |mu|.
    tau = np.empty_like(eta_i)
    stokes = np.empty((n, 4 if solver == "delo" else 3, len(nu), len(mu), 1))
    dz = -np.diff(atm.z)
    if solver == "delo":
        top = np.zeros((4, len(nu), len(mu), 1))
        bottom = np.zeros_like(top)
        bottom[0] = planck(C_LIGHT / wavelength, atm.T[-1])[:, None, None]
        stokes = solve_delo(grid.emis, grid.eta, atm.z, mu, top, bottom)
        for k in range(len(mu)):
            tau[:, :, k, 0] = (
                cumulative_tau(eta_i[:, :, k, 0], dz) + eta_i[0, :, k, 0] * dz[0] / 2
            )
    else:
        for k, ray in enumerate(mu):
            opacity = eta_i[:, :, k, 0]
            tau[:, :, k, 0] = cumulative_tau(opacity, dz) + opacity[0] * dz[0] / 2
            boundary = np.zeros((3, len(nu), 1, 1))
            boundary[0] = planck(C_LIGHT / wavelength, atm.T[-1])[:, None, None]
            stokes[:, :, :, k:k + 1, :] = solve_short_characteristics(
                source[:, :, :, k:k + 1, :], tau[:, :, k, 0], np.array([ray]),
                np.zeros_like(boundary), boundary)
    return nu, x, source, tau, stokes


def spherical_field_cartesian(spherical):
    """Convert [B in G, theta in degrees, chi in degrees] to Cartesian gauss."""
    strength, theta, chi = np.moveaxis(np.asarray(spherical, dtype=float), -1, 0)
    theta, chi = np.deg2rad(theta), np.deg2rad(chi)
    horizontal = strength * np.sin(theta)
    horizontal = np.where(np.remainder(theta, np.pi) == 0, 0.0, horizontal)
    return np.stack((horizontal * np.cos(chi), horizontal * np.sin(chi),
                     strength * np.cos(theta)), axis=-1)


def magnetic_response(col, line, v_turb, wavelength, mu, depth_indices, step=0.01,
                      v_z=0.0, continuum=True, gamma=0.0, B=None, B_unres=0.0,
                      D2=0.0, n_theta=8, n_chi=8, emergent_only=False,
                      spherical=None, angle_step=1.0, hanle=True):
    """Full-DELO response to a field perturbation at individual depth nodes.

    Returns (baseline, response). The baseline Stokes field has shape
    [output_depth, 4, wavelength, mu, 1]; response has shape
    [field_component, perturbation_depth, output_depth, 4, wavelength, mu, 1],
    in Stokes units per gauss for Cartesian components Bx, By, Bz;
    perturbation depths follow depth_indices. Each response is the derivative
    with respect to the nodal field value in the discretized model, not an
    integral kernel per unit length. With emergent_only=True, only output
    depth 0 is stored in response; baseline still contains every output depth.

    J^K_Q, populations, continuum, atmospheric parameters and boundary
    conditions are fixed. The line emission and all seven propagation
    coefficients, including their effect on optical depth, are recomputed by
    physical_flow for each perturbation. Test step-size convergence; very
    small steps can amplify floating-point noise. With spherical=[B, theta, chi]
    (or [depth, 3]), angles and angle_step are in degrees and the response axis
    is [B, theta, chi], per G or degree. The supplied angles define directional
    paths at zero field and poles. Strength uses a second-order forward
    difference when B < step; otherwise differences are centered. Inclination
    follows a smooth signed-angle path through poles. Do not supply both B and
    spherical. Storage scales with both
    the number of selected perturbation depths and all output depths.
    hanle=False removes precession from each perturbed calculation only.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive in gauss")
    indices = np.asarray(depth_indices)
    n = len(col["height_km"])
    if (indices.ndim != 1 or indices.size == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= n)
            or np.unique(indices).size != indices.size):
        raise ValueError(f"depth_indices must be distinct integers in [0, {n})")
    if spherical is not None and B is not None:
        raise ValueError("specify either B or spherical, not both")
    if spherical is not None and (not np.isfinite(angle_step) or angle_step <= 0):
        raise ValueError("angle_step must be finite and positive in degrees")
    field = (np.asarray(spherical, dtype=float) if spherical is not None
             else np.zeros((n, 3)) if B is None else np.asarray(B, dtype=float))
    if field.shape == (3,):
        field = np.broadcast_to(field, (n, 3))
    if field.shape != (n, 3) or not np.all(np.isfinite(field)):
        raise ValueError(f"field must be finite with shape (3,) or ({n}, 3)")
    if spherical is not None and (np.any(field[:, 0] < 0)
                                  or np.any((field[:, 1] < 0) | (field[:, 1] > 180))):
        raise ValueError("spherical strength must be nonnegative and theta in [0, 180] degrees")
    field = field.copy()
    cartesian = spherical_field_cartesian(field) if spherical is not None else field
    options = dict(v_z=v_z, continuum=continuum, gamma=gamma, solver="delo",
                   B_unres=B_unres, D2=D2, n_theta=n_theta, n_chi=n_chi, hanle=hanle)
    baseline = physical_flow(col, line, v_turb, wavelength, mu, B=cartesian, **options)[-1]
    output_depths = 1 if emergent_only else len(baseline)
    response = np.empty((3, len(indices), output_depths) + baseline.shape[1:])
    for component in range(3):
        for position, depth in enumerate(indices):
            delta = angle_step if spherical is not None and component > 0 else step
            plus, minus = field.copy(), field.copy()
            plus[depth, component] += delta
            minus[depth, component] -= delta
            forward_only = spherical is not None and component == 0 and field[depth, 0] < delta
            if (not np.isfinite(plus[depth, component])
                    or plus[depth, component] == field[depth, component]
                    or (not forward_only and (not np.isfinite(minus[depth, component])
                                              or minus[depth, component] == field[depth, component]))):
                raise ValueError("step cannot be represented at the specified field value")
            forward_field = spherical_field_cartesian(plus) if spherical is not None else plus
            forward = physical_flow(col, line, v_turb, wavelength, mu, B=forward_field, **options)[-1]
            if forward_only:
                plus[depth, component] += delta
                if plus[depth, component] == field[depth, component] + delta or not np.isfinite(plus[depth, component]):
                    raise ValueError("strength step cannot be represented")
                second = physical_flow(col, line, v_turb, wavelength, mu,
                                       B=spherical_field_cartesian(plus), **options)[-1]
                derivative = (-3 * baseline + 4 * forward - second) / (2 * delta)
            else:
                backward_field = spherical_field_cartesian(minus) if spherical is not None else minus
                backward = physical_flow(col, line, v_turb, wavelength, mu, B=backward_field, **options)[-1]
                derivative = (forward - backward) / (2 * delta)
            response[component, position] = derivative[:output_depths]
    if not np.all(np.isfinite(response)):
        raise ValueError("magnetic response contains non-finite values")
    return baseline, response


def response_per_km(response, depth_indices, height_km):
    """Normalize nodal responses by their full-grid trapezoidal height weights."""
    heights = np.asarray(height_km, dtype=float)
    indices = np.asarray(depth_indices)
    response = np.asarray(response)
    if (heights.ndim != 1 or len(heights) < 2 or not np.all(np.isfinite(heights))
            or np.any(np.diff(heights) >= 0)):
        raise ValueError("height_km must contain at least two finite, strictly decreasing heights")
    if (indices.ndim != 1 or indices.size == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(heights))
            or np.unique(indices).size != indices.size):
        raise ValueError("depth_indices must be distinct valid integer indices")
    if response.ndim < 2 or response.shape[1] != len(indices):
        raise ValueError("response axis 1 must match depth_indices")
    spacing = -np.diff(heights)
    weights = np.empty_like(heights)
    weights[0], weights[-1] = spacing[0] / 2, spacing[-1] / 2
    weights[1:-1] = (spacing[:-1] + spacing[1:]) / 2
    shape = (1, len(indices)) + (1,) * (response.ndim - 2)
    return response / weights[indices].reshape(shape)


def spherical_rf_description(spherical):
    """Describe the supplied coordinate path, including singular directions."""
    strength, theta, chi = spherical
    result = f"Spherical B, theta, chi = ({strength:g}, {theta:g}, {chi:g}) [G, deg, deg]"
    if strength == 0:
        result += "; B RF follows supplied direction (B=0)"
    elif theta == 0 or theta == 180:
        result += "; theta RF follows supplied chi (pole)"
    return result


def plot_magnetic_response(response, depth_indices, height_km, wavelength, mu, line, outdir,
                           emergent_only=False, per_km=False, spherical=None):
    """Plot depth propagation at line center and emergent spectral RF for one representative ray."""
    os.makedirs(outdir, exist_ok=True)
    ray = int(np.argmin(np.abs(np.asarray(mu) - 0.5)))
    center = int(np.argmin(np.abs(np.asarray(wavelength) - line.lambda0)))
    components = ("B", "theta_B", "chi_B") if spherical is not None else ("Bx", "By", "Bz")
    stokes = ("I", "Q", "U", "V")
    for position, depth in enumerate(depth_indices):
        for kind in (("emergent",) if emergent_only else ("depth", "emergent")):
            fig, axes = plt.subplots(3, 4, figsize=(18, 9), constrained_layout=True)
            for component, label in enumerate(components):
                for s, name in enumerate(stokes):
                    ax = axes[component, s]
                    if kind == "depth":
                        x = height_km
                        y = response[component, position, :, s, center, ray, 0]
                        ax.axvline(height_km[depth], color="black", linestyle="--", linewidth=0.8)
                        ax.set_xlabel("Output height [km]")
                    else:
                        x = wavelength * 1e7
                        y = response[component, position, 0, s, :, ray, 0]
                        ax.set_xlabel("Wavelength [nm]")
                    if kind == "emergent":
                        y = y * C_LIGHT / wavelength**2 * 1e-7
                    ax.plot(x, y / W_TO_CGS)
                    if kind == "emergent":
                        format_spectral_axis(ax)
                    unit = "nm" if kind == "emergent" else "Hz"
                    parameter_unit = "degree" if spherical is not None and component > 0 else "G"
                    ax.set_ylabel(f"d{name}/d{label} [SI per {unit} per {parameter_unit}"
                                  + (" per km]" if per_km else "]"))
                    ax.grid(alpha=0.3)
            detail = (f"line-center wavelength={wavelength[center] * 1e7:.6f} nm"
                      if kind == "depth" else "emergent at top grid point")
            fig.suptitle(f"Fixed-J, fixed-population RF; perturbation index {depth}, "
                         f"height={height_km[depth]:g} km, mu={mu[ray]:g}; {detail}"
                         + (f"\n{spherical_rf_description(spherical)}"
                            if spherical is not None else ""))
            suffix = "propagation" if kind == "depth" else "emergent"
            normalization_suffix = "_per_km" if per_km else ""
            prefix = "rf_spherical" if spherical is not None else "rf"
            path = os.path.join(outdir, f"{prefix}_{suffix}_depth{depth}{normalization_suffix}.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved {path}")


def response_map_coordinates(height_km, wavelength):
    """Return ascending height and wavelength cell edges and the SI per-nm conversion."""
    height_km = np.asarray(height_km)
    wavelength = np.asarray(wavelength)
    if len(height_km) < 2 or np.any(np.diff(height_km) >= 0):
        raise ValueError("height_km must contain at least two strictly decreasing heights")
    heights = height_km[::-1]
    height_edges = np.r_[heights[0], (heights[:-1] + heights[1:]) / 2, heights[-1]]
    wavelength_nm = wavelength * 1e7
    wavelength_edges = np.r_[wavelength_nm[0], (wavelength_nm[:-1] + wavelength_nm[1:]) / 2,
                             wavelength_nm[-1]]
    conversion = C_LIGHT / wavelength**2 * 1e-7 / W_TO_CGS
    return height_edges, wavelength_edges, conversion


def rf_parameter_suffix(B, step):
    """Format the field components and finite-difference step for RF filenames."""
    bx, by, bz = (str(float(value)) for value in B)
    return f"_Bx_{bx}_By_{by}_Bz_{bz}_step_{float(step)}"


def spherical_rf_parameter_suffix(spherical, step, angle_step):
    strength, theta, chi = (str(float(value)) for value in spherical)
    return (f"_B_{strength}_theta_{theta}_chi_{chi}_step_{float(step)}"
            f"_angle_step_{float(angle_step)}")


def rf_map_display(height_km, wavelength, mu, continuum_intensity, baseline):
    """Return display limits, wavelength scaling and optional emergent Stokes profiles."""
    heights = np.asarray(height_km)
    wavelength = np.asarray(wavelength)
    mu = np.asarray(mu)
    upper = min(800., heights[0])
    ray = int(np.argmin(np.abs(mu - 0.5)))
    if continuum_intensity is None:
        scale = C_LIGHT / wavelength**2 * 1e-7 / W_TO_CGS
    else:
        continuum_intensity = np.asarray(continuum_intensity)
        if (continuum_intensity.shape != (len(wavelength), len(mu))
                or not np.all(np.isfinite(continuum_intensity))
                or np.any(continuum_intensity <= 0)):
            raise ValueError("continuum_intensity must be positive with shape [wavelength, mu]")
        scale = 1 / continuum_intensity[:, ray]
    profiles = None
    if baseline is not None:
        baseline = np.asarray(baseline)
        if baseline.shape != (len(heights), 4, len(wavelength), len(mu), 1):
            raise ValueError("baseline must contain all heights, four Stokes components, wavelengths and rays")
        profiles = baseline[0, :, :, :, 0]
    return (heights[-1], upper), ray, scale, profiles


def spectral_plot_values(stokes, wavelength=None):
    """Return SI intensity and fractional polarization percentages for one ray."""
    emergent = stokes / W_TO_CGS
    if wavelength is not None:
        emergent = emergent * (C_LIGHT / wavelength**2 * 1e-7)[None, :]
    if emergent.shape[0] == 3:
        emergent = np.vstack((emergent, np.zeros((1, emergent.shape[1]))))
    values = stokes_percent(emergent)
    values[3, np.abs(values[3]) < 1e-15] = 0.0
    return values


def rf_map_axes(rows, profiles, wavelength, mu):
    """Create aligned spectrum and response panels."""
    if profiles is None:
        fig, axes = plt.subplots(rows, 4, figsize=(24, 8) if rows == 1 else (26, 18),
                                 constrained_layout=True, squeeze=False)
        return fig, axes
    fig = plt.figure(figsize=(24, 12) if rows == 1 else (26, 20), constrained_layout=True)
    grid = fig.add_gridspec(rows + 1, 4, height_ratios=[1] + [1.5] * rows)
    axes = np.empty((rows, 4), dtype=object)
    values = [spectral_plot_values(profiles[:, :, k], wavelength) for k in range(len(mu))]
    labels = (r"$I_\lambda$ [W m$^{-2}$ nm$^{-1}$ sr$^{-1}$]",
              "Q/I [%]", "U/I [%]", "V/I [%]")
    for s, name in enumerate(("I", "Q", "U", "V")):
        profile_ax = fig.add_subplot(grid[0, s])
        for k, ray in enumerate(mu):
            profile_ax.plot(wavelength * 1e7, values[k][s], label=f"mu={ray:g}")
        profile_ax.set_ylabel(labels[s])
        profile_ax.set_title(f"Emergent {name}")
        profile_ax.grid(alpha=0.3)
        if s == 0:
            profile_ax.legend()
        format_spectral_axis(profile_ax)
        for row in range(rows):
            axes[row, s] = fig.add_subplot(grid[row + 1, s], sharex=profile_ax)
    return fig, axes


def plot_magnetic_response_maps(response, depth_indices, height_km, wavelength, mu, outdir, B, step,
                                per_km=False, spherical=None, angle_step=1.0,
                                continuum_intensity=None, baseline=None):
    """Plot emergent RFs; blank rows are uncomputed nodes."""
    height_km = np.asarray(height_km)
    wavelength = np.asarray(wavelength)
    indices = np.asarray(depth_indices)
    field = np.asarray(B, dtype=float)
    if field.shape != (3,) or not np.all(np.isfinite(field)):
        raise ValueError("B must be a finite Cartesian vector with shape (3,)")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive in gauss")
    field_values = tuple(str(float(value)) for value in field)
    step_value = str(float(step))
    height_edges, wavelength_edges, _ = response_map_coordinates(height_km, wavelength)
    height_limits, ray, conversion, profiles = rf_map_display(
        height_km, wavelength, mu, continuum_intensity, baseline)
    if height_limits[0] >= height_limits[1]:
        raise ValueError("model must extend below 800 km to display emergent RF maps")
    os.makedirs(outdir, exist_ok=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.7")
    components = ("B", "theta_B", "chi_B") if spherical is not None else ("Bx", "By", "Bz")
    for component, label in enumerate(components):
        fig, axes = rf_map_axes(1, profiles, wavelength, mu)
        for s, name in enumerate(("I", "Q", "U", "V")):
            values = np.full((len(height_km), len(wavelength)), np.nan)
            values[indices] = response[component, :, 0, s, :, ray, 0] * conversion
            values = np.ma.masked_invalid(values[::-1])
            limit = np.max(np.abs(values)) if values.count() else 0.
            if limit == 0:
                limit = 1e-30
            ax = axes[0, s]
            image = ax.pcolormesh(wavelength_edges, height_edges, values, cmap=cmap,
                                  vmin=-limit, vmax=limit, shading="flat")
            ax.set_title(f"d{name}/d{label}" + (" / I_c" if continuum_intensity is not None else ""))
            ax.set_xlabel("Wavelength [nm]")
            ax.set_ylabel("Height [km]")
            ax.set_ylim(*height_limits)
            format_spectral_axis(ax)
            parameter_unit = r"deg$^{-1}$" if spherical is not None and component > 0 else r"G$^{-1}$"
            units = (parameter_unit if continuum_intensity is not None
                     else r"W m$^{-2}$ nm$^{-1}$ sr$^{-1}$ " + parameter_unit)
            fig.colorbar(image, ax=ax, label=units + (r" km$^{-1}$" if per_km else ""))
        if spherical is None:
            detail = f"B=({', '.join(field_values)}) G; finite-difference step={step_value} G"
            suffix = rf_parameter_suffix(field, step)
        else:
            detail = (f"{spherical_rf_description(spherical)}; "
                      f"steps={step:g} G, {angle_step:g} deg")
            suffix = spherical_rf_parameter_suffix(spherical, step, angle_step)
        normalized_detail = "\nRF divided by emergent continuum I_c(lambda)" if continuum_intensity is not None else ""
        fig.suptitle(f"Emergent fixed-J, fixed-population RF to {label}; mu={mu[ray]:g}\n{detail}"
                     + normalized_detail)
        normalization_suffix = (("_per_km" if per_km else "")
                                + ("_continuum" if continuum_intensity is not None else "")
                                + ("_profiles" if profiles is not None else ""))
        prefix = "rf_spherical" if spherical is not None else "rf"
        path = os.path.join(outdir, f"{prefix}_map_{label}{suffix}"
                                    f"{normalization_suffix}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def plot_magnetic_propagation_maps(response, depth_indices, height_km, wavelength, mu, outdir,
                                   height_limits=None, per_km=False, spherical=None,
                                   continuum_intensity=None, baseline=None):
    """Plot wavelength versus output-height RFs for each fixed perturbation node."""
    height_km = np.asarray(height_km)
    wavelength = np.asarray(wavelength)
    if response.shape[2] != len(height_km):
        raise ValueError("propagation maps require responses at every output depth")
    if height_limits is not None:
        height_limits = np.asarray(height_limits, dtype=float)
        if (height_limits.shape != (2,) or not np.all(np.isfinite(height_limits))
                or height_limits[0] >= height_limits[1]):
            raise ValueError("height_limits must contain finite, increasing heights in km")
    height_edges, wavelength_edges, _ = response_map_coordinates(height_km, wavelength)
    default_limits, ray, conversion, profiles = rf_map_display(
        height_km, wavelength, mu, continuum_intensity, baseline)
    if height_limits is None:
        height_limits = default_limits
        if height_limits[0] >= height_limits[1]:
            raise ValueError("model must extend below 800 km or specify a propagation height range")
    os.makedirs(outdir, exist_ok=True)
    for position, depth in enumerate(depth_indices):
        fig, axes = rf_map_axes(3, profiles, wavelength, mu)
        components = ("B", "theta_B", "chi_B") if spherical is not None else ("Bx", "By", "Bz")
        for component, label in enumerate(components):
            for s, name in enumerate(("I", "Q", "U", "V")):
                ax = axes[component, s]
                values = response[component, position, ::-1, s, :, ray, 0] * conversion
                limit = np.max(np.abs(values))
                if limit == 0:
                    limit = 1e-30
                image = ax.pcolormesh(wavelength_edges, height_edges, values, cmap="RdBu_r",
                                      vmin=-limit, vmax=limit, shading="flat")
                ax.axhline(height_km[depth], color="black", linestyle="--", linewidth=0.8)
                ax.set_title(f"d{name}/d{label}" + (" / I_c" if continuum_intensity is not None else ""))
                ax.set_xlabel("Wavelength [nm]")
                ax.set_ylabel("Output height [km]")
                if height_limits is not None:
                    ax.set_ylim(*height_limits)
                format_spectral_axis(ax)
                parameter_unit = r"deg$^{-1}$" if spherical is not None and component > 0 else r"G$^{-1}$"
                units = (parameter_unit if continuum_intensity is not None
                         else r"W m$^{-2}$ nm$^{-1}$ sr$^{-1}$ " + parameter_unit)
                fig.colorbar(image, ax=ax, label=units + (r" km$^{-1}$" if per_km else ""))
        fig.suptitle(f"Fixed-J, fixed-population propagation RF; perturbation index {depth}, "
                     f"height={height_km[depth]:g} km, mu={mu[ray]:g}"
                     "\nDashed line: perturbed node; each color scale is independent"
                     + ("\nRF divided by emergent continuum I_c(lambda)"
                        if continuum_intensity is not None else "")
                     + (f"\n{spherical_rf_description(spherical)}"
                        if spherical is not None else ""))
        normalization_suffix = (("_per_km" if per_km else "")
                                + ("_continuum" if continuum_intensity is not None else "")
                                + ("_profiles" if profiles is not None else ""))
        prefix = "rf_spherical" if spherical is not None else "rf"
        path = os.path.join(outdir, f"{prefix}_propagation_map_depth{depth}{normalization_suffix}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def plot_spectra(wavelength, nu, stokes, mu, line, delta_lambda_ref, outdir, continuum,
                 solver="sc", field_label="", B=None, spectral_axis="both"):
    """Plot top-boundary I and Q/I, U/I, V/I against physical spectral coordinates."""
    if spectral_axis not in ("frequency", "wavelength", "both"):
        raise ValueError("spectral_axis must be 'frequency', 'wavelength', or 'both'")
    os.makedirs(outdir, exist_ok=True)
    wavelength_nm = wavelength * 1e7
    prefix = f"{solver}_{'continuum' if continuum else 'line'}"
    field_suffix = ""
    orientation_label = ""
    if B is not None:
        B = np.asarray(B, dtype=float)
        if B.shape != (3,) or not np.all(np.isfinite(B)):
            raise ValueError("B must be a finite Cartesian vector with shape (3,)")
        horizontal = np.hypot(B[0], B[1])
        strength = np.hypot(horizontal, B[2])
        inclination = np.degrees(np.arctan2(horizontal, B[2])) if strength else None
        azimuth = np.degrees(np.arctan2(B[1], B[0])) if horizontal else None
        inc = f"{inclination:.6f}" if inclination is not None else "NA"
        azi = f"{azimuth:.6f}" if azimuth is not None else "NA"
        field_suffix = f"_B{strength:.6f}G_inc{inc}deg_azi{azi}deg"
        orientation_label = (f"|B|={strength:.3f} G, inclination={inc} deg, "
                             f"azimuth={azi} deg")
        if inclination is None or azimuth is None:
            orientation_label += " (NA: undefined)"
    axes = (
        ("wavelength", wavelength_nm, "Wavelength [nm]", True),
        ("frequency", (line.nu0 + nu) / 1e9, "Frequency [GHz]", False),
    )
    for name, coordinate, xlabel, per_wavelength in axes:
        if spectral_axis != "both" and name != spectral_axis:
            continue
        fig, panels = plt.subplots(1, 4, figsize=(19, 5.2), constrained_layout=True)
        order = np.argsort(coordinate)
        for k, ray in enumerate(mu):
            values = spectral_plot_values(stokes[0, :, :, k, 0],
                                          wavelength if per_wavelength else None)
            for i, ax in enumerate(panels):
                ax.plot(coordinate[order], values[i, order], label=f"mu={ray:g}")
                ax.set_xlabel(xlabel)
                format_spectral_axis(ax)
                ax.grid(alpha=0.3)
        panels[0].set_ylabel(
            r"$I_\lambda$ [W m$^{-2}$ nm$^{-1}$ sr$^{-1}$]" if per_wavelength
            else r"$I_\nu$ [W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$]")
        panels[1].set_ylabel("Q/I [%]")
        panels[2].set_ylabel("U/I [%]")
        panels[3].set_ylabel("V/I [%]")
        panels[0].legend()
        fig.suptitle(
            "Emergent spectra (" + solver + "): "
            + ("line + continuum" if continuum else "line only")
            + (f"\n{field_label}" if field_label else "")
            + (f"\n{orientation_label}" if orientation_label else "")
        )
        path = os.path.join(outdir, f"{prefix}_{name}{field_suffix}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--outdir", default=OUT)
    parser.add_argument("--n-lambda", type=int, default=241)
    parser.add_argument("--extent", type=float, default=12.0,
                        help="grid half-width in minimum local Doppler widths")
    parser.add_argument("--lambda-range-nm", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="explicit wavelength range in nm, instead of --extent")
    parser.add_argument("--mu", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.33, 0.5, 0.75, 1.0])
    parser.add_argument("--v-z", type=float, default=0.0,
                        help="constant vertical bulk velocity in km/s, positive upward")
    parser.add_argument("--solver", choices=("sc", "delo"), default="sc",
                        help="sc: uncoupled scalar formal solution; delo: polarized DELO-linear")
    parser.add_argument("--spectral-axis", choices=("frequency", "wavelength", "both"), default="both",
                        help="spectral plot x-axis: absolute frequency, wavelength, or both (default)")
    field_group = parser.add_mutually_exclusive_group()
    field_group.add_argument("--b-field", type=float, nargs=3, metavar=("BX", "BY", "BZ"),
                             default=None, help="constant Cartesian magnetic field in gauss")
    field_group.add_argument("--b-spherical", type=float, nargs=3, metavar=("B", "THETA", "CHI"),
                             help="field strength [G], inclination and azimuth [degrees]; selects spherical RFs")
    parser.add_argument("--b-unres", type=float, default=0.,
                        help="strength in gauss of isotropic unresolved component")
    parser.add_argument("--d2", type=float, default=0.,
                        help="elastic depolarization rate in s^-1, not Q_elast")
    parser.add_argument("--n-theta", type=int, default=8, help="unresolved-field polar quadrature")
    parser.add_argument("--n-chi", type=int, default=8, help="unresolved-field azimuth quadrature")
    parser.add_argument("--mass", type=float, default=87.62, help="atomic mass in amu")
    parser.add_argument("--gamma-deg", type=float, default=90.0)
    parser.add_argument("--rf-depth", nargs="+", metavar="INDEX",
                        help="zero-based perturbation nodes, or 'all' for every node (requires --solver delo)")
    parser.add_argument("--rf-step", type=float, default=0.01, metavar="GAUSS",
                        help="centered magnetic finite-difference step [G] (default: 0.01)")
    parser.add_argument("--rf-angle-step", type=float, default=None, metavar="DEGREES",
                        help="spherical angular finite-difference step [degrees] (default: 1)")
    parser.add_argument("--rf-npz-parameters", action="store_true",
                        help="include B and step in the NPZ filename; refuse to overwrite it")
    parser.add_argument("--rf-per-km", action="store_true",
                        help="normalize nodal RFs by their full-grid height weights in km")
    parser.add_argument("--rf-emergent-only", action="store_true",
                        help="store only the emergent RF, rather than RFs at every output depth")
    parser.add_argument("--rf-maps-only", action="store_true",
                        help="skip the per-node propagation and spectral RF plots")
    parser.add_argument("--rf-propagation-maps", action="store_true",
                        help="also plot wavelength versus output-height maps for selected perturbation nodes")
    parser.add_argument("--rf-show-stokes", action="store_true",
                        help="show emergent I and Q/I, U/I, V/I profiles above RF maps")
    parser.add_argument("--rf-continuum-normalized", action="store_true",
                        help="divide RF maps by emergent continuum-only intensity")
    parser.add_argument("--rf-output-height-range-km", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="zoom propagation maps to this output-height range in km; color scales use all heights")
    opacity_group = parser.add_mutually_exclusive_group()
    opacity_group.add_argument("--continuum", dest="continuum", action="store_true",
                               help="include continuum inferred from log_tau_line (default)")
    opacity_group.add_argument("--line-only", dest="continuum", action="store_false",
                               help="omit the inferred continuum")
    parser.set_defaults(continuum=True)
    args = parser.parse_args()
    spherical = args.b_spherical
    if spherical is not None:
        if (not np.all(np.isfinite(spherical)) or spherical[0] < 0
                or not 0 <= spherical[1] <= 180):
            parser.error("--b-spherical requires finite values, B >= 0 and theta in [0, 180] degrees")
        args.b_field = spherical_field_cartesian(spherical)
    elif args.b_field is None:
        args.b_field = (0., 0., 0.)
    if args.rf_angle_step is not None and (spherical is None or args.rf_depth is None):
        parser.error("--rf-angle-step requires --b-spherical and --rf-depth")
    angle_step = 1.0 if args.rf_angle_step is None else args.rf_angle_step
    if spherical is not None and args.rf_depth is not None and (
            not np.isfinite(angle_step) or angle_step <= 0):
        parser.error("--rf-angle-step must be finite and positive")
    if args.rf_depth is not None and args.solver != "delo":
        parser.error("--rf-depth requires --solver delo")
    if args.rf_depth is None and (args.rf_emergent_only or args.rf_maps_only
                                  or args.rf_propagation_maps or args.rf_npz_parameters or args.rf_per_km
                                  or args.rf_show_stokes or args.rf_continuum_normalized):
        parser.error("RF plot and storage options require --rf-depth")
    if args.rf_emergent_only and args.rf_propagation_maps:
        parser.error("--rf-propagation-maps requires all output depths; omit --rf-emergent-only")
    if args.rf_output_height_range_km is not None and not args.rf_propagation_maps:
        parser.error("--rf-output-height-range-km requires --rf-propagation-maps")
    normalization_suffix = "_per_km" if args.rf_per_km else ""
    npz_prefix = "magnetic_response_spherical" if spherical is not None else "magnetic_response"
    npz_filename = f"{npz_prefix}{normalization_suffix}.npz"
    if args.rf_npz_parameters:
        if not np.all(np.isfinite(args.b_field)):
            parser.error("--b-field must contain finite values")
        if not np.isfinite(args.rf_step) or args.rf_step <= 0:
            parser.error("--rf-step must be finite and positive in gauss")
        suffix = (spherical_rf_parameter_suffix(spherical, args.rf_step, angle_step)
                  if spherical is not None else rf_parameter_suffix(args.b_field, args.rf_step))
        npz_filename = (f"{npz_prefix}{suffix}"
                        f"{normalization_suffix}.npz")
        if os.path.lexists(os.path.join(args.outdir, npz_filename)):
            parser.error(f"NPZ output already exists: {os.path.join(args.outdir, npz_filename)}")

    col, header = read_model(resolve_model(args.model))
    if args.rf_depth is not None:
        if args.rf_depth == ["all"]:
            args.rf_depth = list(range(len(col["height_km"])))
        else:
            try:
                args.rf_depth = [int(index) for index in args.rf_depth]
            except ValueError:
                parser.error("--rf-depth must be a list of integer indices or 'all' alone")
    line, v_turb = model_parameters(col, header, args.mass)
    wavelength, width = wavelength_grid(
        line, line.doppler_width(col["T_K"], v_turb), args.n_lambda, args.extent, args.lambda_range_nm)
    mu = np.array(args.mu)
    nu, x, source, tau, stokes = physical_flow(
        col, line, v_turb, wavelength, mu, args.v_z * 1e5, args.continuum,
        np.deg2rad(args.gamma_deg), args.solver, B=args.b_field, B_unres=args.b_unres,
        D2=args.d2, n_theta=args.n_theta, n_chi=args.n_chi)
    print(f"x {x.shape}; source {source.shape}; tau {tau.shape}; Stokes {stokes.shape}")
    print(f"Fixed prescribed Jbar tensors; {args.solver} transfer; "
          f"B={tuple(args.b_field)} G, B_unres={args.b_unres:g} G, D2={args.d2:g} s^-1.")
    print("Fixed populations; two-level alignment neglects stimulated and multilevel alignment effects.")
    if args.continuum:
        print("Gray thermal continuum inferred from the static total line-center optical depth.")
        print("The half-cell optical depth is recorded but not traversed by the formal solution.")
        ratio = continuum_from_line_center(col, line, v_turb) / continuum_from_tau500(col)[1]
        print(f"chi_c(line-centre inversion) / chi_c(tau500): min {ratio.min():.3g}, "
              f"median {np.median(ratio):.3g}, max {ratio.max():.3g}")
    if args.v_z != 0:
        print("Bulk velocity does not update the prescribed radiation tensors.")
    field_label = (f"B={tuple(args.b_field)} G, B_unres={args.b_unres:g} G, "
                   f"D2={args.d2:g} s^-1")
    plot_spectra(wavelength, nu, stokes, mu, line, width, args.outdir, args.continuum,
                 args.solver, field_label=field_label, B=args.b_field, spectral_axis=args.spectral_axis)
    if args.rf_depth is not None:
        continuum_reference = (emergent_continuum_intensity(col, line, v_turb, wavelength, mu)
                               if args.rf_continuum_normalized else None)
        baseline, response = magnetic_response(
            col, line, v_turb, wavelength, mu, args.rf_depth, step=args.rf_step,
            v_z=args.v_z * 1e5, continuum=args.continuum, gamma=np.deg2rad(args.gamma_deg),
            B_unres=args.b_unres, D2=args.d2,
            n_theta=args.n_theta, n_chi=args.n_chi, emergent_only=args.rf_emergent_only,
            B=None if spherical is not None else args.b_field,
            spherical=spherical, angle_step=angle_step)
        if args.rf_per_km:
            response = response_per_km(response, args.rf_depth, col["height_km"])
        path = os.path.join(args.outdir, npz_filename)
        with open(path, "xb" if args.rf_npz_parameters else "wb") as output:
            np.savez_compressed(output, response=response, stokes=baseline, depth_indices=args.rf_depth,
                                height_km=col["height_km"], wavelength_cm=wavelength, mu=mu,
                                output_depth_indices=(np.array([0]) if args.rf_emergent_only
                                                      else np.arange(len(col["height_km"]))),
                                field_gauss=args.b_field, step_gauss=args.rf_step,
                                b_unres_gauss=args.b_unres, D2_per_s=args.d2,
                                gamma_deg=args.gamma_deg, v_z_km_s=args.v_z,
                                continuum=args.continuum, n_theta=args.n_theta, n_chi=args.n_chi,
                                response_normalization="per_km" if args.rf_per_km else "nodal",
                                response_coordinates="spherical" if spherical is not None else "cartesian",
                                response_parameters=(["B", "theta_B", "chi_B"] if spherical is not None
                                                     else ["Bx", "By", "Bz"]),
                                response_parameter_units=(["G", "degree", "degree"] if spherical is not None
                                                          else ["G", "G", "G"]),
                                **({"continuum_intensity_nu": continuum_reference}
                                   if continuum_reference is not None else {}),
                                **({"field_spherical": spherical, "angle_step_deg": angle_step}
                                   if spherical is not None else {}),
                                model_file=resolve_model(args.model))
        components = "B,theta_B,chi_B" if spherical is not None else "Bx,By,Bz"
        print(f"Saved {path}; RF shape {response.shape} [{components}; input depth; output depth; IQUV; wavelength; mu; phi]")
        plot_options = ({"spherical": spherical} if spherical is not None else {})
        plot_magnetic_response_maps(response, args.rf_depth, col["height_km"], wavelength, mu,
                                    args.outdir, B=args.b_field, step=args.rf_step, per_km=args.rf_per_km,
                                    continuum_intensity=continuum_reference,
                                    baseline=baseline if args.rf_show_stokes else None,
                                    **({"spherical": spherical, "angle_step": angle_step}
                                       if spherical is not None else {}))
        if args.rf_propagation_maps:
            plot_magnetic_propagation_maps(response, args.rf_depth, col["height_km"], wavelength, mu,
                                           args.outdir, height_limits=args.rf_output_height_range_km,
                                           per_km=args.rf_per_km, continuum_intensity=continuum_reference,
                                           baseline=baseline if args.rf_show_stokes else None, **plot_options)
        if not args.rf_maps_only:
            plot_magnetic_response(response, args.rf_depth, col["height_km"], wavelength, mu, line,
                                   args.outdir, emergent_only=args.rf_emergent_only, per_km=args.rf_per_km,
                                   **plot_options)


if __name__ == "__main__":
    main()
