"""Frequency-resolved emissivity and propagation matrix at every grid point.

Two-level atom Jl = 0 -> Ju = 1, unpolarized lower level, complete
redistribution, same profile functions Phi^Q_{KK'} (LL04 Eq. 10.40) and same
magnetic-frame geometry as Chapter_13_magnetic_branch_plots.py /
Special_cases.py:

    j_i(nu, Omega) = f*eta0/(c00 dnu_D) * Re[ (1 - eps) * sum_K' Phi^0_{0K'} T^K'_0(i) J00
                         + sum_{K',Q} (-1)^Q Phi^Q_{2K'} T^K'_Q(i) conj(rho^2_{-Q}) ]
                       + eps * B_nu(T) * eta_i(nu, Omega)                  (line part)
                       + chi_c * B_nu(T) * delta_{i,I}                      (continuum)
    eta_i = f*eta0/(c00 dnu_D) * Re[sum_K' Phi^0_{0K'} T^K'_0(i)]  + chi_c * delta_{i,I}
    rho_i = sign * f*eta0/(c00 dnu_D) * Im[sum_K' Phi^0_{0K'} T^K'_0(i)]  (i = Q,U,V)

with f = 1 - exp(-h nu0/kT) the stimulated-emission correction of the line opacity and
the photon destruction probability (a scalar, NOT the emission vector, which is j_i / emis)
    eps = C_ul f / (A_ul + C_ul f)            (see destruction_probability).
chi_c is the continuum opacity (unpolarized, purely thermal, constant across the line).
Total line-plus-continuum source function: S(nu) = (eta_l S_l + chi_c B) / (eta_l + chi_c).
When the optional upper population is supplied, use the population difference
for opacity and spontaneous emission for the isotropic part. The rank-2
emission uses lower-population radiative pumping and the two-level Hanle
relaxation below, without the thermal stimulated-emission factor. This is a
fixed-population approximation, not a multilevel polarized equilibrium:
stimulated emission is included as an isotropic population correction to
propagation but its effects on upper-level alignment and polarized propagation
are neglected. Other transitions and their alignment transfer are also omitted.

with T^K'_Q evaluated in the magnetic frame, and Q/U (and rho_Q/rho_U) rotated
back to the reference of the vertical frame, as in the "fixed_gamma_rotate_qu_back"
mode. The source-unit rank-2 quantity called rho^2_Q in the code is
conj([D^T J^2]_Q) / (1 + (C_ul + D2)/A + i Q Hu), with J^2 in the vertical frame
(see rho2_magnetic); it is not the physical
density matrix until combined with the appropriate population normalization.

Units: eta in cm^-1, emission j_i (array name emis) in erg s^-1 cm^-3 Hz^-1 sr^-1 when J^K_Q is in
erg s^-1 cm^-2 Hz^-1 sr^-1 (J^K_Q is the profile-weighted line average).
"""
import os
import sys
from functools import lru_cache

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_PARENT)
for _p in (_HERE, _PARENT, _ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

from Old.functions_prt import wigner_D2  # noqa: E402
from Profile_fun import W3  # noqa: E402
from atmosphere import C_LIGHT, K_B  # noqa: E402
from grid_tensors import QS, tensor_basis_angles  # noqa: E402
from line_profiles import NU_LARMOR, voigt_function  # noqa: E402

H_PLANCK = 6.62607015e-27
POLE_TOL = 1e-10


@lru_cache(maxsize=1)
def _phi_coefficients():
    """Angular coefficients of the generalized profiles Phi^Q_{KK'} for Jl=0, Ju=1.

    Returns C[K, K', Q+2, Mu+1, Mu'+1] built from Wigner 3-j symbols (LL04 Eq. 10.40).
    Phi^Q_{KK'}(x) = sum_{Mu,Mu'} C[...] * (profile pair of Zeeman components Mu, Mu').
    Independent of frequency and field, so it is computed once and cached.
    """
    Ju, Jl, Ml = 1, 0, 0
    C = np.zeros((3, 3, 5, 3, 3))
    for K in range(3):
        for Kp in range(3):
            pref = np.sqrt(3 * (2 * Ju + 1) * (2 * K + 1) * (2 * Kp + 1))
            for Q in QS:
                for Mu in (-1, 0, 1):
                    for Mup in (-1, 0, 1):
                        q, qp = Mu, Mup
                        C[K, Kp, Q + 2, Mu + 1, Mup + 1] = pref * (
                            (-1) ** (1 + Ju - Mu + qp)
                            * W3(Ju, Jl, 1, -Mu, Ml, q)
                            * W3(Ju, Jl, 1, -Mup, Ml, qp)
                            * W3(Ju, Ju, K, Mu, -Mup, -int(Q))
                            * W3(1, 1, Kp, q, -qp, -int(Q))
                        )
    return C


def phi_table(x, vH, a):
    """Vectorised absorption-type profiles Phi^Q_{KK'}(x), shape [3, 3, 5, nx].

    x is the frequency in Doppler units (positive on the red-to-line-center side as
    defined in point_emission_and_propagation), vH = gJu * nu_L * B / dnu_D is the
    Zeeman shift in Doppler units and a the Voigt damping parameter. Each of the three
    Zeeman components (M = -1, 0, 1) is a Voigt profile shifted by M*vH; the pair
    products are projected on the angular coefficients of _phi_coefficients.
    Same definition as Profile_fun.Phi_generalized.
    """
    x = np.asarray(x, dtype=float)
    # phi_M(x) = wofz(x - M vH + i a) / sqrt(pi)
    prof = np.array([voigt_function(x - M * vH, a) for M in (-1, 0, 1)])
    pair = 0.5 * (prof[:, None, :] + np.conj(prof)[None, :, :])  # [Mu, Mu', nx]
    return np.einsum("klqmn,mnx->klqx", _phi_coefficients(), pair)


def phi_table_disp(x, vH, a):
    """Dispersion counterpart of phi_table, shape [3, 3, 5, nx].

    Built from the imaginary parts (Faraday-Voigt functions) of the Zeeman component
    profiles. Used for the magneto-optical terms rho_Q, rho_U, rho_V of the
    propagation matrix; same arguments as phi_table.
    """
    x = np.asarray(x, dtype=float)
    prof = np.array([voigt_function(x - M * vH, a) for M in (-1, 0, 1)])
    pair = (prof[:, None, :] - np.conj(prof)[None, :, :]) / (2j)
    return np.einsum("klqmn,mnx->klqx", _phi_coefficients(), pair).real


def phi00_norm():
    """Normalization c00 such that Phi^0_{00}(x) = c00 * phi(x) at B = 0.

    Dividing by it makes eta0/(c00*dnu_D) * Phi^0_00 integrate to eta0 over frequency.
    """
    return _phi_coefficients()[0, 0, 2].sum()


def magnetic_frame_geometry(mu, phi, theta_B, chi_B, gamma):
    """Observer geometry in the magnetic frame, for a grid of rays.

    The magnetic frame has its z axis along B. For each ray (mu, phi) of the vertical
    frame this returns the ray's polar/azimuthal angles in the magnetic frame
    (theta_mag, chi_mag) and the angle by which Q/U must be rotated to go back to the
    vertical-frame reference direction (back_rot). The Stokes reference axis is
    gamma from the theta direction. Rays at the magnetic pole have an undefined
    azimuth and get chi = 0. Replicates prepare_magnetic_branch_state (B_vector=None,
    mode "fixed_gamma_rotate_qu_back"). Shapes [nmu, nphi].
    """
    theta = np.arccos(np.clip(mu, -1.0, 1.0))[:, None] * np.ones((1, len(phi)))
    chi = np.ones((len(mu), 1)) * np.asarray(phi)[None, :]
    st, ct, sc, cc = np.sin(theta), np.cos(theta), np.sin(chi), np.cos(chi)
    los = np.stack([st * cc, st * sc, ct], axis=-1)
    e_th = np.stack([ct * cc, ct * sc, -st], axis=-1)
    e_ch = np.stack([-sc, cc, np.zeros_like(sc)], axis=-1)
    qref = np.cos(gamma) * e_th + np.sin(gamma) * e_ch

    cz, sz = np.cos(-chi_B), np.sin(-chi_B)
    cy, sy = np.cos(-theta_B), np.sin(-theta_B)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot = ry @ rz
    los_m = los @ rot.T
    qref_m = qref @ rot.T
    qref_m = qref_m - np.sum(qref_m * los_m, axis=-1, keepdims=True) * los_m
    qref_m /= np.linalg.norm(qref_m, axis=-1, keepdims=True)

    theta_m = np.arccos(np.clip(los_m[..., 2], -1.0, 1.0))
    at_pole = np.hypot(los_m[..., 0], los_m[..., 1]) <= POLE_TOL
    chi_m = np.where(at_pole, 0.0, np.arctan2(los_m[..., 1], los_m[..., 0]))
    theta_m = np.where(at_pole, np.where(los_m[..., 2] >= 0.0, 0.0, np.pi), theta_m)

    sm, cm, scm, ccm = np.sin(theta_m), np.cos(theta_m), np.sin(chi_m), np.cos(chi_m)
    e_th_m = np.stack([cm * ccm, cm * scm, -sm], axis=-1)
    e_ch_m = np.stack([-scm, ccm, np.zeros_like(scm)], axis=-1)
    gamma_transport = np.arctan2(
        np.sum(qref_m * e_ch_m, axis=-1), np.sum(qref_m * e_th_m, axis=-1)
    )
    return theta_m, chi_m, gamma_transport - gamma


def _rotate_pair(q, u, psi):
    """Rotate the (Q, U) pair by reference-axis angle psi: Q' = Q cos2psi + U sin2psi, U' = -Q sin2psi + U cos2psi."""
    c2, s2 = np.cos(2 * psi), np.sin(2 * psi)
    return q * c2 + u * s2, -q * s2 + u * c2


def planck(nu, T):
    """Planck function B_nu(T) [erg s^-1 cm^-2 Hz^-1 sr^-1]; used for the thermal (collisional) part of the emission j_i."""
    return 2 * H_PLANCK * nu**3 / C_LIGHT**2 / np.expm1(H_PLANCK * nu / (K_B * T))


def stimulated_factor(nu0, T):
    """Stimulated-emission correction f = 1 - exp(-h nu0 / (k T)) of the line opacity (f -> 1 as T -> 0)."""
    return -np.expm1(-H_PLANCK * nu0 / (K_B * T))


def destruction_probability(line, T, C_ul, stimulated=True):
    """Photon destruction probability eps = C_ul f / (A_ul + C_ul f).

    f = 1 - exp(-h nu0 / kT) accounts for stimulated emission; stimulated=False sets
    f = 1 and gives eps = C_ul / (A_ul + C_ul). Depth dependence enters through T and
    C_ul (line_state.C_ul[k]). eps = 0 for C_ul = 0 and eps -> 1 for C_ul >> A_ul.
    """
    f = stimulated_factor(line.nu0, T) if stimulated else 1.0
    return C_ul * f / (line.A_ul + C_ul * f)


def eta0(line, n_l):
    """Frequency-integrated line absorption coefficient [cm^-1 Hz], WITHOUT the
    stimulated-emission factor (multiply by stimulated_factor(nu0, T) for the effective opacity)."""
    lam = C_LIGHT / line.nu0
    gratio = (2 * line.J_u + 1) / (2 * line.J_l + 1)
    return gratio * lam**2 * line.A_ul * n_l / (8 * np.pi)


def rho2_magnetic(J2, line, B, theta_B, chi_B, D2, C_ul, hanle=True):
    """Source-unit rank-2 Hanle response in the magnetic frame.

    J2 is J^2_Q = oint dOmega/4pi T^2_Q(i) S_i in the vertical frame (LL04 Eq. 5.157,
    as returned by grid_tensors.jkq_from_stokes). It is rotated into the frame where B
    is the quantization axis, [J^2_Q]_B = sum_P D_{PQ} J^2_P, where the Hanle operator
    is diagonal. Since rho^2_Q ~ (-1)^Q J^2_{-Q} = conj(J^2_Q):
        rho^2_Q = conj([J^2_Q]_B) / (1 + (D2 + C_ul)/A + i Q Hu),   Hu = 2 pi nu_L gJu B / A.
    This is not the population-normalized physical density matrix. Collisions
    (elastic D2 and inelastic C_ul) damp every Q equally; the magnetic term
    i Q Hu rotates and damps Q != 0 components (Hanle effect). B = 0 gives a pure damping.
    hanle=False removes only the precession term, retaining the magnetic-frame rotation.
    """
    Hu = 2 * np.pi * NU_LARMOR * B * line.g_u / line.A_ul if hanle else 0.0
    jmag = wigner_D2(chi_B, theta_B, 0.0).T @ J2
    return np.conj(jmag) / (1.0 + (D2 + C_ul) / line.A_ul + 1j * QS * Hu)


def point_emission_and_propagation(
    JKQ, line, mu, phi, nu, T, n_l, B, theta_B, chi_B, v_los, vmic, D2, C_ul,
    gamma=0.0, rho_sign=1.0, chi_c=0.0, stimulated=True, damping=None, v_x=0.0, v_y=0.0,
    n_u=None, wavelength_profile=False, hanle=True,
):
    """Local emissivity and propagation matrix at one depth point for ONE magnetic field.

    Inputs: JKQ [3, 5] radiation tensors (index [K, Q+2], vertical frame); mu, phi ray
    grid; nu offsets from line center; T, n_l the temperature and lower-level density;
    (B, theta_B, chi_B) the field vector; v_los is the vertical velocity, v_x and v_y
    the horizontal velocities, and vmic the microturbulent velocity [cm/s].
    damping is the dimensionless Voigt a, or None for natural broadening only.
    D2, C_ul are collisional rates; gamma is the Stokes reference angle; chi_c continuum
    opacity [cm^-1]; stimulated selects the stimulated-emission factor f in the line
    opacity and in the destruction probability eps (see destruction_probability).
    When n_u is supplied, use it for the stimulated-emission correction to the
    opacity (if stimulated=True) and for the isotropic spontaneous emission.
    Rank-2 emission uses two-level pumping proportional to n_l B_lu J^2_Q,
    neglecting stimulated-emission effects on alignment and polarized opacity.
    Other transitions' alignment pumping and relaxation are not included.
    wavelength_profile uses a linear wavelength Doppler coordinate rather than
    the default frequency coordinate. Positive projected velocity is outward.
    The line source is (1 - eps) J00 + eps B_nu; collisions also damp rho^2 through
    (D2 + C_ul)/A. The continuum adds chi_c to eta_I and chi_c B_nu to j_I only.
    Steps: Doppler width and damping -> Zeeman profile tables Phi -> radiation-tensor
    basis in the magnetic frame -> rho^2 (Hanle + collisions) -> emission j_i and eta per
    ray -> rotate Q/U back to the vertical-frame reference -> add the thermal part
    eps B_nu eta -> add the continuum.
    Returns (emis, eta): emis [4, nnu, nmu, nphi] (j_I, j_Q, j_U, j_V) and eta [7, nnu, nmu, nphi] at one depth point.
    For an unresolved field on top of this field use
    point_emission_and_propagation_unresolved.

    eta order: (eta_I, eta_Q, eta_U, eta_V, rho_Q, rho_U, rho_V).
    """
    dnu_D = line.doppler_width(T, vmic)
    a = line.A_ul / (4 * np.pi * dnu_D) if damping is None else damping
    if not np.isfinite(a) or a < 0:
        raise ValueError("damping must be finite and non-negative")
    vH = line.g_u * NU_LARMOR * B / dnu_D
    c00 = phi00_norm()
    f_stim = stimulated_factor(line.nu0, T) if stimulated else 1.0
    amp_radiation = f_stim * eta0(line, n_l) / (c00 * dnu_D)
    if n_u is None:
        amp = amp_radiation
        population_emission = None
    else:
        if not np.isfinite(n_u) or n_u < 0:
            raise ValueError("n_u must be finite and non-negative")
        gratio = (2 * line.J_u + 1) / (2 * line.J_l + 1)
        effective_lower = n_l - n_u / gratio if stimulated else n_l
        if effective_lower <= 0:
            raise ValueError("population-based line opacity must be positive")
        amp = eta0(line, effective_lower) / (c00 * dnu_D)
        population_emission = (eta0(line, n_u / gratio) / (c00 * dnu_D)
                               * (2 * H_PLANCK * line.nu0**3 / C_LIGHT**2))

    theta_m, chi_m, back = magnetic_frame_geometry(mu, phi, theta_B, chi_B, gamma)
    basis = tensor_basis_angles(theta_m, chi_m, gamma)  # [4, 3, 5, nmu, nphi]
    rho2 = rho2_magnetic(JKQ[2], line, B, theta_B, chi_B, D2, C_ul, hanle=hanle)
    eps = destruction_probability(line, T, C_ul, stimulated)
    beta0 = 1.0 - eps
    j00 = JKQ[0, 2]
    sign = (-1.0) ** QS

    nnu, nmu, nphi = len(nu), len(mu), len(phi)
    emis = np.zeros((4, nnu, nmu, nphi))
    eta = np.zeros((7, nnu, nmu, nphi))

    for im, m in enumerate(mu):
        # nu is the offset nu - nu0; project the velocity onto each ray.
        if v_x == 0.0 and v_y == 0.0:
            if wavelength_profile:
                wavelength = C_LIGHT / (line.nu0 + nu)
                x = (wavelength - line.lambda0 * (1 - v_los * m / C_LIGHT))
                x /= line.lambda0 * dnu_D / line.nu0
            else:
                x = (-nu + line.nu0 * v_los * m / C_LIGHT) / dnu_D
            tab = phi_table(x, vH, a)[..., None]
            tab_d = phi_table_disp(x, vH, a)[..., None]
        else:
            projected = (v_los * m + np.sqrt(max(0.0, 1.0 - m * m))
                         * (v_x * np.cos(phi) + v_y * np.sin(phi)))
            if wavelength_profile:
                wavelength = C_LIGHT / (line.nu0 + nu[:, None])
                x = (wavelength - line.lambda0 * (1 - projected[None, :] / C_LIGHT))
                x /= line.lambda0 * dnu_D / line.nu0
            else:
                x = (-nu[:, None] + line.nu0 * projected[None, :] / C_LIGHT) / dnu_D
            tab = phi_table(x.ravel(), vH, a).reshape(3, 3, 5, nnu, nphi)
            tab_d = phi_table_disp(x.ravel(), vH, a).reshape(3, 3, 5, nnu, nphi)
        # absorption-like K=0 block: sum_K' Phi^0_{0K'}(x) T^K'_0(i); [4, nx, nphi]
        absorb = np.einsum("kxp,ikp->ixp", tab[0, :, 2], basis[:, :, 2, im])
        # rank-2 block: sum_{K',Q} (-1)^Q Phi^Q_{2K'} T^K'_Q(i) conj(rho2_{-Q})
        scat2 = np.einsum(
            "kqxp,ikqp,q->ixp", tab[2], basis[..., im, :], sign * np.conj(rho2[::-1])
        )
        disp = np.einsum("kxp,ikp->ixp", tab_d[0, :, 2], basis[:, :, 2, im].real)
        eta_c = amp * absorb
        if population_emission is None:
            scat = amp * (beta0 * j00 * absorb + scat2)
        else:
            scat = population_emission * absorb + eta0(line, n_l) / (c00 * dnu_D) * scat2

        comp = np.concatenate([eta_c.real, rho_sign * amp * disp[1:]])
        eta[:, :, im, :] = comp
        # rotate Q/U and rho_Q/rho_U back to the vertical-frame reference
        for (cq, cu) in ((1, 2), (4, 5)):
            q2, u2 = _rotate_pair(eta[cq, :, im, :], eta[cu, :, im, :], back[im][None, :])
            eta[cq, :, im, :], eta[cu, :, im, :] = q2, u2

        s = scat.real
        eq, eu = _rotate_pair(s[1], s[2], back[im][None, :])
        emis[0, :, im, :], emis[1, :, im, :] = s[0], eq
        emis[2, :, im, :], emis[3, :, im, :] = eu, s[3]

    if eps > 0.0 and population_emission is None:
        emis += eps * planck(line.nu0, T) * eta[[0, 1, 2, 3]]
    if chi_c > 0.0:
        eta[0] += chi_c
        # Continuum emission follows B at each frequency; the line source keeps nu0
        # because the Einstein relations fix it there.
        thermal = planck(line.nu0 + nu, T) if wavelength_profile else planck(line.nu0, T)
        emis[0] += chi_c * np.reshape(thermal, (-1, 1, 1))
    return emis, eta


def isotropic_field_directions(n_theta=8, n_chi=8):
    """Quadrature nodes and weights for averaging over directions uniform on the sphere.

    Gauss-Legendre in cos(theta) (n_theta nodes) times a uniform midpoint rule in
    chi (n_chi nodes). Returns flat arrays (theta, chi, weights) of length
    n_theta * n_chi; weights sum to 1, so sum(w * f) is the sphere average of f.
    The rule is exact for spherical harmonics up to degree 2*n_theta - 1 in
    cos(theta) and n_chi - 1 in chi, enough for the rank-2 radiation tensors.
    """
    x, w = np.polynomial.legendre.leggauss(n_theta)
    chi = 2 * np.pi * (np.arange(n_chi) + 0.5) / n_chi
    th = np.repeat(np.arccos(x), n_chi)
    ch = np.tile(chi, n_theta)
    wt = np.repeat(w / 2.0, n_chi) / n_chi
    return th, ch, wt


def total_field_samples(B, theta_B, chi_B, B_unres, n_theta=8, n_chi=8):
    """Field vectors B_mean + B_unres * n for n uniform on the sphere.

    The mean field (B, theta_B, chi_B) is the resolved field; B_unres is the
    strength of the unresolved random component added on top of it. Returns
    (B_tot, theta_tot, chi_tot, weights): the strength and direction of each
    sampled total field and its quadrature weight (weights sum to 1).
    If the sum vanishes the direction is arbitrary and set to (0, 0); this is
    harmless because the Zeeman/Hanle terms are then zero.
    """
    th, ch, wt = isotropic_field_directions(n_theta, n_chi)
    mean = B * np.array([np.sin(theta_B) * np.cos(chi_B),
                         np.sin(theta_B) * np.sin(chi_B),
                         np.cos(theta_B)])
    rnd = B_unres * np.stack([np.sin(th) * np.cos(ch), np.sin(th) * np.sin(ch), np.cos(th)], -1)
    tot = mean[None, :] + rnd
    b_tot = np.linalg.norm(tot, axis=-1)
    safe = np.where(b_tot > 0, b_tot, 1.0)
    theta_tot = np.where(b_tot > 0, np.arccos(np.clip(tot[:, 2] / safe, -1.0, 1.0)), 0.0)
    chi_tot = np.where(b_tot > 0, np.arctan2(tot[:, 1], tot[:, 0]), 0.0)
    return b_tot, theta_tot, chi_tot, wt


def point_emission_and_propagation_unresolved(
    JKQ, line, mu, phi, nu, T, n_l, B, theta_B, chi_B, B_unres, v_los, vmic, D2, C_ul,
    gamma=0.0, rho_sign=1.0, n_theta=8, n_chi=8, chi_c=0.0, stimulated=True,
    damping=None, v_x=0.0, v_y=0.0, wavelength_profile=False, n_u=None, hanle=True,
):
    """emis and eta at one depth point for a mean field plus an unresolved isotropic component.

    The physical field is B_mean + B_unres * n, with n a random direction uniform on
    the sphere (B_unres = 0 reduces exactly to point_emission_and_propagation; B = 0
    gives a purely isotropic field of strength B_unres). For each sampled total field
    the full local physics is evaluated (Zeeman profiles, Hanle-modified rho^2, Faraday
    terms) and the emission j_i and all seven eta/rho coefficients are averaged with the same
    weights. Averaging the coefficients, not the Stokes profiles, is what the transfer
    equation needs for a sub-resolution field; averaging emis and eta together keeps
    the emission and absorption mutually consistent. The continuum chi_c does not depend
    on the field and passes through the average unchanged (weights sum to 1).

    Accuracy: n_theta x n_chi direction nodes. With B_unres >> B or small Hu the default
    8x8 is accurate to ~1e-5 or better. When B ~ B_unres and Hu >> 1 the total field
    can pass near zero and the integrand is sharply peaked, so raise n_theta, n_chi
    (24x24 gives ~1e-8 at B = B_unres = 5 G, but ~3e-3 at 50 G) and check convergence.
    """
    b_tot, t_tot, c_tot, wt = total_field_samples(B, theta_B, chi_B, B_unres, n_theta, n_chi)
    emis = eta = 0.0
    for b, t, c, w in zip(b_tot, t_tot, c_tot, wt):
        e, h = point_emission_and_propagation(
            JKQ, line, mu, phi, nu, T, n_l, b, t, c, v_los, vmic, D2, C_ul,
            gamma=gamma, rho_sign=rho_sign, chi_c=chi_c, stimulated=stimulated,
            damping=damping, v_x=v_x, v_y=v_y, wavelength_profile=wavelength_profile,
            n_u=n_u, hanle=hanle,
        )
        emis = emis + w * e
        eta = eta + w * h
    return emis, eta


def _grid_coefficients(grid, gamma, rho_sign, n_theta, n_chi, stimulated, include_continuum,
                       wavelength_profile=False, hanle=True):
    """Yield emission and propagation coefficients at each depth."""
    a = grid.atm
    state = grid.line_state
    strength, inclination, azimuth = a.magnetic_angles()
    damping = state.damping
    for k in range(a.N):
        chi_c = a.chi_c[k] if include_continuum else 0.0
        if a.B_unres[k] > 0:
            yield point_emission_and_propagation_unresolved(
                grid.JKQ[k], grid.line, grid.mu, grid.phi, grid.nu,
                a.T[k], state.n_l[k], strength[k], inclination[k], azimuth[k], a.B_unres[k],
                a.v_z[k], a.v_turb[k], state.D2[k], state.C_ul[k],
                gamma=gamma, rho_sign=rho_sign, n_theta=n_theta, n_chi=n_chi,
                chi_c=chi_c, stimulated=stimulated, damping=damping[k],
                v_x=a.v_x[k], v_y=a.v_y[k], wavelength_profile=wavelength_profile,
                n_u=None if state.n_u is None else state.n_u[k], hanle=hanle,
            )
            continue
        yield point_emission_and_propagation(
            grid.JKQ[k], grid.line, grid.mu, grid.phi, grid.nu,
            a.T[k], state.n_l[k], strength[k], inclination[k], azimuth[k], a.v_z[k], a.v_turb[k],
            state.D2[k], state.C_ul[k], gamma=gamma, rho_sign=rho_sign,
            chi_c=chi_c, stimulated=stimulated, damping=damping[k],
            v_x=a.v_x[k], v_y=a.v_y[k], n_u=None if state.n_u is None else state.n_u[k],
            wavelength_profile=wavelength_profile, hanle=hanle,
        )


def line_emissivity(grid, gamma=0.0, n_theta=8, n_chi=8, stimulated=True):
    """Return line-only I, Q, U emission [depth, 3, frequency, mu, phi]."""
    return np.stack([
        emis[:3] for emis, _ in _grid_coefficients(
            grid, gamma, 1.0, n_theta, n_chi, stimulated, include_continuum=False
        )
    ])


def fill_grid(grid, gamma=0.0, rho_sign=1.0, n_theta=8, n_chi=8, stimulated=True,
              wavelength_profile=False, hanle=True):
    """Fill grid.emis and grid.eta from grid.JKQ, atmosphere, and line properties.

    The line state supplies depth-dependent n_l, optional n_u, D2 and C_ul (hence a depth-dependent photon
    destruction probability); the atmosphere supplies the thermodynamic, velocity,
    magnetic and continuum-opacity (chi_c) fields. Depths with atm.B_unres > 0 use
    the mean-plus-unresolved-field average
    (point_emission_and_propagation_unresolved); all others use the single mean
    field directly. n_theta, n_chi set the direction quadrature of that average.
    wavelength_profile selects a linear wavelength Doppler coordinate.
    hanle=False suppresses precession only; Zeeman and propagation terms retain the field.
    """
    for k, (emis, eta) in enumerate(_grid_coefficients(
        grid, gamma, rho_sign, n_theta, n_chi, stimulated, include_continuum=True,
        wavelength_profile=wavelength_profile, hanle=hanle
    )):
        grid.emis[k], grid.eta[k] = emis, eta
    return grid
