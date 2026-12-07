"""Coverage-dependent thermochemistry: quadratic (mean-field) lateral interactions.

OFF BY DEFAULT.  A mechanism built without an ``interaction`` argument takes a
static Python branch and is bit-identical to the non-interacting code.

WHY THIS EXISTS
---------------
Every published Rh(211) result in the 2016 JACS archive uses a coverage-dependent
energy model, and circx had no code for one at all (``model.k`` ignored its
``batch`` argument entirely).  That is a *representability* limit, distinct from
the per-site balance limit fixed in MECH-155/156, and it is what stops a
self-consistent circx run of those mechanisms at any tolerance.

THE MODEL
---------
The total surface energy is quadratic in the coverages::

    E(theta) = sum_i E_i^0 theta_i + 1/2 sum_ij eps_ij theta_i theta_j

so each adsorbate's *differential* energy is LINEAR in coverage::

    mu_i(theta) = dE/dtheta_i = E_i^0 + sum_j eps_ij theta_j
                = mu_i^0 + delta_i(theta),      delta_i = (eps @ theta)_i

``eps`` is symmetric with units of energy per unit coverage.  ``eps = 0``
recovers the ideal (non-interacting) mechanism exactly.

THERMODYNAMIC CONSISTENCY
-------------------------
For column c the interaction shifts the reaction free energy by::

    dG_c(theta) = sum_i M_ic delta_i(theta)

and the rate constant by a Broensted-Evans-Polanyi transfer coefficient beta_c::

    ln k_c(theta) = ln k_c^0 - beta_c * dG_c(theta) / RT

Because circx stores forward and reverse as SEPARATE columns with
``M[:, rev] = -M[:, fwd]``, a forward/reverse pair gives::

    ln k_f - ln k_r = ln(k_f^0 / k_r^0) - (beta_f + beta_r) * dG_fwd / RT

so microscopic reversibility -- the requirement that ``K_eq`` shift by exactly
``exp(-dG/RT)`` under the SAME theta-dependent energies -- holds **iff
beta_f + beta_r = 1**, for ANY split.  The default ``beta = 0.5`` everywhere
satisfies it by construction, and :meth:`Interaction.check_reversibility`
asserts it rather than trusting it.  A late-transition-state step is
``beta_f = 1, beta_r = 0``; an early one is the reverse.

THE JACOBIAN TERM, WHICH IS THE ACTUAL BLOCKER
----------------------------------------------
``pssh._analytical_dr_dx`` documents a power-law assumption and computes only
``dr_j/dtheta_m = r_j * a_mj / theta_m``.  With a coverage-dependent ``k`` the
true derivative gains a second term::

    dr_j/dtheta_m = r_j * (a_mj / theta_m  +  dln k_j / dtheta_m)
    dln k_j/dtheta_m = -beta_j / RT * sum_i M_ij eps_im

Lane P2 measured the omitted term at 2.9x-5.1x the retained one on Rh(211), so
dropping it does not merely slow convergence -- it points the Newton step in the
wrong direction.  :meth:`Interaction.dlnk_dtheta` supplies it.

WHAT THIS BREAKS, STATED PLAINLY
--------------------------------
``mu`` is linear in theta, so ``k`` is EXPONENTIAL in theta and the rate law
``r_j = k_j(theta) * prod theta^a`` is no longer polynomial.  The Newton PSSH
path needs only ``r`` and ``dr/dtheta`` and is unaffected.  **The K-tensor / QB
path (pssh_o2, qcspax, the h*cspax integrators) assumes polynomial rates and
cannot represent this exactly.**  Do not enable interactions on those solvers
and expect agreement; that is a modelling limit, not a bug to tune away.

CatMAP additionally multiplies ``eps`` by a piecewise-linear response function of
the total coverage (``smooth_piecewise_linear``, verified by lane P2 against the
archive to 4.441e-16).  **That is NOT implemented here, and this module is NOT an
approximation to it -- it is a different model.**  Measured against the archive's
own parameters (2016 JACS Rh(211), cutoff 1.0, slope 1, smoothing 0.05):

    f(0.500) = 0.000000   f(0.714) = 0.000000   f(0.950) = 0.000000
    f(1.000) = 0.012500   f(1.428) = 0.299561   f(2.000) = 0.500000

The response is a THRESHOLD, not a ramp: it is exactly zero below the cutoff.  At
the published state (sum theta = 0.713839) the cross-site multiplier is therefore
**exactly 0** -- cross-site interactions are entirely switched off -- and the
same-site multiplier, evaluated at ``2 * sum theta`` per the archive's doubling
convention, is 0.2996.  This module applies both at full strength.  The gap is
not small: max |delta_mu| is 10.3028 eV (228.9 RT) here versus 1.5887 eV
(35.3 RT) for the archive form, so the exponentials differ by roughly 1e84.

Use this module for a mechanism whose interactions genuinely ARE quadratic.  Do
not use it to reproduce a CatMAP model with a response function and report the
difference as solver error.

WHICH SOLVER PATHS ACTUALLY CARRY THE INTERACTION -- READ BEFORE USING
---------------------------------------------------------------------
The coverage-dependent ``k`` and its Jacobian term are wired into
``pssh._analytical_dr_dx`` ONLY.  Two other implementations of the same contract
exist and do NOT carry it:

* ``circx/mkm/pssh_qb.py`` -- ``make_qb_dr_dx``, a drop-in replacement, and
  **the shipped default** (``backend="qb"``, ``circx_integrator.py:84``: "no call
  site ... number in the repository was produced by the qb backend").
* ``circx/mkm/dd_arithmetic.py`` -- ``dd_analytical_dr_dx``, the double-double path.

Neither references ``mkm.interaction`` (grep: 0 hits each).  With
``interaction=None`` that is correct and costs nothing.  **With an interaction
attached, the flagship integrator on its DEFAULT backend would silently use an
interaction-free Jacobian** -- the same class of defect as the omitted
``f*dk/dx`` term this module exists to supply, measured by lane P2 at 2.9x-5.1x
the retained term.

So today this feature is usable from the Newton PSSH entry points that route
through ``_analytical_dr_dx``, and NOT from the default integrator path.  Wiring
the QB and double-double paths is unfinished work, not a design choice.
"""

import numpy as np

from jax import numpy as jnp
from jax.lax import Precision


class Interaction:
    """Quadratic (mean-field) coverage-dependent thermochemistry.

    Parameters
    ----------
    eps : (n_surf, n_surf) array
        Symmetric interaction matrix, energy per unit coverage, in the SAME
        units and species order as the surface block of the mechanism.
    RT : float
        Thermal energy in those units.
    beta : (n_col,) array or float, optional
        Broensted-Evans-Polanyi transfer coefficient per column, default 0.5.
        A forward/reverse pair MUST sum to 1 for microscopic reversibility;
        :meth:`check_reversibility` verifies it.
    symmetrize : bool
        Replace ``eps`` by ``(eps + eps.T) / 2``.  A non-symmetric ``eps`` does
        not derive from any quadratic energy, so this defaults to True and
        reports the asymmetry it removed.
    """

    def __init__(self, eps, RT, beta=0.5, symmetrize=True):
        eps = np.asarray(eps, dtype=float)
        if eps.ndim != 2 or eps.shape[0] != eps.shape[1]:
            raise ValueError("eps must be square, got %r" % (eps.shape,))
        self.asymmetry = float(np.max(np.abs(eps - eps.T))) if eps.size else 0.0
        if symmetrize:
            eps = 0.5 * (eps + eps.T)
        self.eps = jnp.asarray(eps)
        self.n_surf = eps.shape[0]
        self.RT = float(RT)
        self._beta_in = beta
        self.beta = None          # set by bind(), which knows n_col

    # -- binding ---------------------------------------------------------
    def bind(self, M, nobs):
        """Attach to a mechanism: validate shapes and build the column map.

        ``M`` is the full (n_species, n_col) stoichiometric matrix in the
        mechanism's own species order; ``nobs`` is the number of gas species.
        """
        M = np.asarray(M, dtype=float)
        n_surf = M.shape[0] - nobs
        if n_surf != self.n_surf:
            raise ValueError(
                "eps is %dx%d but the mechanism has %d surface species"
                % (self.n_surf, self.n_surf, n_surf))
        self.M_surf = jnp.asarray(M[nobs:, :])            # (n_surf, n_col)
        self.n_col = M.shape[1]
        b = self._beta_in
        beta = np.full(self.n_col, float(b)) if np.isscalar(b) \
            else np.asarray(b, dtype=float)
        if beta.shape != (self.n_col,):
            raise ValueError("beta must be scalar or (n_col,), got %r"
                             % (beta.shape,))
        self.beta = jnp.asarray(beta)
        # dlnk_c/dtheta_m = -beta_c / RT * sum_i M_ic eps_im       (n_col, n_surf)
        self._dlnk = -(self.beta[:, None] / self.RT) * jnp.dot(
            self.M_surf.T, self.eps, precision=Precision.HIGHEST)
        return self

    # -- the model -------------------------------------------------------
    def delta_mu(self, theta):
        """Interaction correction to each adsorbate's differential energy."""
        return jnp.dot(self.eps, theta, precision=Precision.HIGHEST)

    def dlnk(self, theta):
        """Additive shift to ``log k`` for every column, at this coverage."""
        dG = jnp.dot(self.M_surf.T, self.delta_mu(theta),
                     precision=Precision.HIGHEST)      # (n_col,)
        return -(self.beta / self.RT) * dG

    def dlnk_dtheta(self, theta=None):
        """(n_col, n_surf) Jacobian of ``log k``. Constant: mu is linear."""
        return self._dlnk

    # -- guards ----------------------------------------------------------
    def check_reversibility(self, pairs=None, atol=1e-12):
        """Verify beta_f + beta_r == 1 on every forward/reverse column pair.

        Pairs are detected from the stoichiometry itself (a reverse column is
        the exact negative of its forward column), not assumed from ordering.
        Returns the list of pairs checked.
        """
        if self.beta is None:
            raise RuntimeError("call bind() before check_reversibility()")
        Ms = np.asarray(self.M_surf)
        beta = np.asarray(self.beta)
        if pairs is None:
            pairs, used = [], set()
            for a in range(self.n_col):
                if a in used:
                    continue
                for b in range(a + 1, self.n_col):
                    if b not in used and np.array_equal(Ms[:, b], -Ms[:, a]):
                        pairs.append((a, b))
                        used.update((a, b))
                        break
        bad = [(a, b, float(beta[a] + beta[b])) for a, b in pairs
               if abs(beta[a] + beta[b] - 1.0) > atol]
        if bad:
            raise ValueError(
                "microscopic reversibility violated: beta_f + beta_r must be 1 "
                "for every forward/reverse pair, got %r" % (bad[:5],))
        return pairs
