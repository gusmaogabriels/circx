"""Spatial transport choices for ``tcat_full.build_full_model``.

Each factory returns ``transport(t, z, T, gas, p, forcing)`` and leaves every
finite reaction and surface coverage in the shared full-model adapter::

    transport = build_fe_transport(bed, grid, operators)
    model = build_full_model(mechanism, bed, grid, operators,
                             transport=transport, rate_basis="per-site")

Pass the actual mechanism's declared rate basis; per-site and per-catalyst-mass
constants are not interchangeable. Select the spatial operator explicitly:

* ``build_fd_transport``: limited nodal upwind2, distinct from raw upwind2;
* ``build_fe_transport``: mass-lumped linear FE with minimal-edge stabilization;
* ``build_fv_transport``: continuous MUSCL-MC finite-volume face fluxes.

The historical PSU outlet remains explicit in each factory. None silently
replaces it with a different physical outflow condition. These changed spatial
operators have different truncation errors; matched RHS controls do not prove
spatial convergence or that any one is the best reactor approximation.

For live prescribed temperature, supply the full model's temperature and rate
callbacks and the selected transport factory's ``constitutive`` callback.
Its uniform coefficient contract is documented by each factory. This connects
temperature/parameter dependencies without supplying an energy equation or
claiming a consistent arbitrary nonisothermal flow model.

Comparisons of these spatial operators at a single state cover the right-hand
side only. Trajectory gradients and inverse fits require separate checks.
"""
from ._tcat_fd import build_fd_transport
from ._tcat_fe import build_fe_transport
from ._tcat_fv import build_fv_transport

__all__ = ["build_fd_transport", "build_fe_transport", "build_fv_transport"]
