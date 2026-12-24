"""Tensor machinery for the grid: J^K_Q from Stokes, Hanle/collisions, emissivity.

Builds on the existing T (Radiation_fun.py) and wigner_D2 (Old/functions_prt.py).
Everything is expressed in the vertical (local) reference frame, where the ray
direction is (theta, chi) = (arccos(mu), phi) and gamma is the angle of the
Stokes-Q reference axis (gamma = 0 means Q is along the projection of the
vertical onto the plane of the sky, LL04 Table 5.6).

Not included yet: rank-1 (orientation) density-matrix elements, lower-level
polarization, magneto-optical terms.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_PARENT)
for _p in (_HERE, _PARENT, _ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

from Old.functions_prt import wigner_D2  # noqa: E402
from Radiation_fun import T  # noqa: E402
from line_profiles import NU_LARMOR  # noqa: E402
from atmosphere import C_LIGHT  # noqa: E402
from line_profiles import voigt_function  # noqa: E402

QS = np.arange(-2, 3)


def tensor_basis(mu, phi, gamma=0.0):
    """T^K_Q(i, Omega) on the angular grid.

    Returns array [i (I,Q,U,V), K (0..2), Q+2, nmu, nphi].
    """
    theta = np.arccos(np.clip(mu, -1.0, 1.0))[:, None] * np.ones((1, len(phi)))
    chi = np.ones((len(mu), 1)) * np.asarray(phi)[None, :]
    return tensor_basis_angles(theta, chi, gamma)


def tensor_basis_angles(theta, chi, gamma=0.0):
    """T^K_Q(i) for arbitrary-shaped angle arrays; returns [4, 3, 5, *theta.shape]."""
    theta = np.asarray(theta, dtype=float)
    chi = np.broadcast_to(np.asarray(chi, dtype=float), theta.shape)
    gam = np.broadcast_to(np.asarray(gamma, dtype=float), theta.shape)
    basis = np.zeros((4, 3, 5) + theta.shape, dtype=complex)
    for i in range(4):
        for K in range(3):
            for Q in QS:
                if abs(Q) <= K:
                    basis[i, K, Q + 2] = T(i, K, int(Q), theta, chi, gam)
    return basis


def absorption_profile(grid):
    """Normalized, unsplit Voigt profile [depth, frequency, mu, phi].

    The profile is evaluated in the comoving frame using the same projected
    velocity shift as grid_opacity. Zeeman splitting is not included in the
    profile weighting of J^K_Q.
    """
    dnu = grid.line_state.delta_nu_D
    a = grid.line_state.damping
    velocity = grid.atm.projected_velocity(grid.mu, grid.phi)
    x = (
        -grid.nu[None, :, None, None]
        + grid.line.nu0 * velocity[:, None, :, :] / C_LIGHT
    ) / dnu[:, None, None, None]
    prof = voigt_function(x, a[:, None, None, None]).real
    norm = np.einsum("knmp,n->kmp", prof, grid.w_nu)
    if np.any(norm <= 0.0) or not np.all(np.isfinite(norm)):
        raise ValueError("frequency grid does not resolve a positive finite line-profile integral")
    return prof / norm[:, None, :, :]


def jkq_from_stokes(grid, stokes, basis=None, profile=None, gamma=0.0):
    """Profile-weighted J^K_Q(k) from Stokes [depth, IQUV, nu, mu, phi].

    A custom profile may have shape [depth, frequency] (shared by all rays) or
    [depth, frequency, mu], or [depth, frequency, mu, phi]. By default, use
    the local comoving Voigt profile. The profile is normalized on the finite
    frequency grid and neglects Zeeman splitting. gamma is the Stokes reference
    angle, used when basis is not supplied; a custom basis takes precedence.
    Returns [depth, K, Q+2].
    """
    if basis is None:
        basis = tensor_basis(grid.mu, grid.phi, gamma=gamma)
    if profile is None:
        profile = absorption_profile(grid)
    basis = np.asarray(basis)
    profile = np.asarray(profile)
    stokes = np.asarray(stokes)
    basis_shape = (4, 3, 5, len(grid.mu), len(grid.phi))
    if basis.shape != basis_shape or not np.all(np.isfinite(basis)):
        raise ValueError(f"basis must be finite with shape {basis_shape}")
    if not np.all(np.isfinite(profile)):
        raise ValueError("profile must be finite")
    expected = (grid.atm.N, 4, len(grid.nu), len(grid.mu), len(grid.phi))
    if stokes.shape != expected or not np.all(np.isfinite(stokes)):
        raise ValueError(f"stokes must be finite with shape {expected}")
    w_ang = grid.w_mu[:, None] * grid.w_phi[None, :]
    if profile.shape == (grid.atm.N, len(grid.nu)):
        S = np.einsum("kinmp,kn,n,mp->kimp", stokes, profile, grid.w_nu, w_ang)
    elif profile.shape == (grid.atm.N, len(grid.nu), len(grid.mu)):
        S = np.einsum("kinmp,knm,n,mp->kimp", stokes, profile, grid.w_nu, w_ang)
    elif profile.shape == (grid.atm.N, len(grid.nu), len(grid.mu), len(grid.phi)):
        S = np.einsum("kinmp,knmp,n,mp->kimp", stokes, profile, grid.w_nu, w_ang)
    else:
        raise ValueError(
            "profile must have shape "
            f"({grid.atm.N}, {len(grid.nu)}) or "
            f"({grid.atm.N}, {len(grid.nu)}, {len(grid.mu)}) or "
            f"({grid.atm.N}, {len(grid.nu)}, {len(grid.mu)}, {len(grid.phi)}), got {profile.shape}"
        )
    return np.einsum("iKQmp,kimp->kKQ", basis, S) / (4 * np.pi)


def update_jkq_from_stokes(grid, stokes, basis=None, profile=None, gamma=0.0):
    """Integrate a supplied Stokes field and store its tensor in an allocated grid.

    This performs a quadrature, not a transfer solution or an iteration. gamma
    must match the Stokes reference angle; a supplied basis takes precedence.
    """
    return grid.set_JKQ(jkq_from_stokes(grid, stokes, basis=basis, profile=profile, gamma=gamma))


def rotate_tensor(rho_K, alpha, beta, gamma):
    """Rotate a rank-2 tensor array [5] with the Wigner matrix D^2(alpha, beta, gamma)."""
    return wigner_D2(alpha, beta, gamma) @ rho_K


def rotate_stokes(S, gamma):
    """Rotate the Stokes reference axis by gamma. S[..., 0:4] = (I, Q, U, V)."""
    c, s = np.cos(2 * gamma), np.sin(2 * gamma)
    out = np.array(S, dtype=float, copy=True)
    out[..., 1] = c * S[..., 1] + s * S[..., 2]
    out[..., 2] = -s * S[..., 1] + c * S[..., 2]
    return out


def hanle_operator_general(Hu, delta2, theta_B, chi_B):
    """D diag(1 / (1 + delta2 + i Q Hu)) D^dagger for rank 2.

    Same operator as Hanle_fun.hanle_operator, with depolarizing collisions
    delta2 = D^(2) / A_ul. In the magnetic frame the Hanle term is diagonal.
    """
    diag = np.diag(1.0 / (1.0 + delta2 + 1j * QS * Hu))
    D = wigner_D2(chi_B, theta_B, 0.0)
    return D @ diag @ D.conj().T


def solve_rho_point(JKQ, line, B, theta_B, chi_B, D2, C_ul=0.0, w2=1.0):
    """Upper-level rho^K_Q at one point for a two-level atom, no lower-level polarization.

    rho^0_0 = J^0_0 / (1 + C_ul/A) is a placeholder for the full statistical
    equilibrium and equals J^0_0 for C_ul = 0 (as in hanle_polarization_corrected).
    rho^2_Q = w2 * [D H D^dagger conj(J^2)]_Q with the rank-2 relaxation
    1 + (C_ul + D2)/A + i Q Hu and J^2_Q = oint T^2_Q S dOmega/4pi as input.
    w2 is the polarizability factor (1 for Ju=1, Jl=0).
    """
    rho_matrix = np.zeros((3, 5), dtype=complex)
    rho_matrix[0, 2] = JKQ[0, 2] / (1.0 + C_ul / line.A_ul)
    Hu = 2 * np.pi * NU_LARMOR * B * line.g_u / line.A_ul
    H = hanle_operator_general(Hu, (D2 + C_ul) / line.A_ul, theta_B, chi_B)
    rho_matrix[2] = w2 * (H @ np.conj(JKQ[2]))
    return rho_matrix


def solve_rho(grid, w2=1.0):
    """Apply solve_rho_point at every depth; store and return grid.rho_matrix."""
    a = grid.atm
    strength, inclination, azimuth = a.magnetic_angles()
    state = grid.line_state
    for k in range(a.N):
        grid.rho_matrix[k] = solve_rho_point(
            grid.JKQ[k], grid.line, strength[k], inclination[k], azimuth[k], state.D2[k],
            state.C_ul[k], w2
        )
    return grid.rho_matrix


def emissivity_from_rho_grid(rho_matrix, basis):
    """j_i(Omega) = sum_{K,Q} (-1)^Q T^K_Q(i, Omega) conj(rho^K_{-Q}).

    The conjugate follows the convention of Chapter_13_magnetic_branch_plots.py
    (used by Special_cases.py). rho_matrix: [3, 5] at one point (or [N, 3, 5]); basis
    from tensor_basis. Returns [4, nmu, nphi] (or [N, 4, nmu, nphi]); real part.
    """
    phase = (-1.0) ** QS
    rho_m = np.conj(rho_matrix[..., ::-1])  # conj(rho^K_{-Q})
    emis = np.einsum("iKQmp,...KQ->...imp", basis, phase * rho_m)
    return emis.real
