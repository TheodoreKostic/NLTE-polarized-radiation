# 1D response functions for scattering polarization and Hanle effect in normal Zeeman triplet

## GOAL: Devise RF to vector and microturbulent B for Sr 460.7 in a 1D atmosphere where $J_Q^K$ are considered given. 

## Assumptions: 

We know the structure of the atmosphere in thermodynamic parameters: $T, p, \vec{v}, \vec{B}$. Also $\rho$, if needed (can be inferred from EOS).

Given SNAPI or even better Lightweaver, we can calculate the lower level population of the line, continuum opacity, damping coefficient $a$, scattering probability $\epsilon$, and anisotropy $J_Q^K$ (or course in 1D case it will be only 00, and 02). This anisotropy is in general case depth-dependent. 

Flow:

For an ordered description of the current synthesis, see
[Fixed-population magnetic forward model](forward_model.md).

1) Calculate locally the polarized emission vector and absorption matrix. This is pretty much done. 

    The population-based forward path uses prescribed $n_l,n_u,\bar J^K_Q$ and
    two-level radiative pumping for the upper-level alignment, with Hanle
    precession and relaxation by $A_{ul}+C_{ul}+D^{(2)}$. Isotropic stimulated
    emission is included in the propagation coefficient; its effects on
    alignment and polarized propagation are neglected. Pumping and relaxation
    through other transitions are also omitted. This is not a self-consistent
    multilevel polarized solution. The moments and populations remain fixed
    as the field changes, including when Zeeman splitting would alter the
    profile-weighted pumping. $D^{(2)}$ is supplied separately from line
    broadening. The population-based rank-2 emission no longer carries the
    thermal stimulated factor, including at zero field.

    `Polarization-in-spectral-lines/SolveRTE/plot_physical_flow.py --solver delo
    --b-field BX BY BZ --d2 RATE` synthesizes a constant field (gauss) and
    depolarization rate (s^-1); `--b-unres` adds an isotropic microstructured
    field. The `physical_flow` API also accepts depth-dependent arrays. Check
    unresolved-field quadrature convergence when using that option. The gray
    thermal continuum is reconstructed once from the static zero-field model;
    its inversion is sensitive to rounding of the tabulated optical depths.
    Model files can additionally supply `Jbar21_re`, `Jbar21_im`,
    `Jbar22_re`, and `Jbar22_im`; omitted columns default to zero.

    a) Include the turbulent depolarization as an option. 

    b) Include obligatory collisional depolarization. 

2) Implement DELO-like polarized radiative transfer solver to integrate this and get the emergent Stokes profile for given $\mu$. This solver you can take from SNAPI or Lightweaver. Be mindful that none of these probably contain polarized emission. 

3) Implement local reponse to $\vec{B}$. (JAX should be able to get you this one for free?)

4) Propagate the local response through the formal solution. JAX can probably also get this but the question is how much memory / computing time it takes. Maybe we can come up with our own analytical solution (see the appendix of Milic & van Noort, 2017 or was it 2018).

5) Write the paper. 

6) Publish the paper. 

7) Prepare to celebrate! :-)

