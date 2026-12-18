"""Simultaneous physical precision checks for affine Gaussian fits."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .reduction import PrecisionBudget


@jax.jit
def _widths(covariance, tail):
    # Inverting the lower tail avoids cancellation in 1 - tail.
    z = -jax.scipy.special.ndtri(tail)
    return z * jnp.sqrt(jnp.diagonal(covariance, axis1=-2, axis2=-1))


@dataclass(frozen=True, kw_only=True, eq=False)
class GaussianPrecision:
    """Build a precision callback for a prespecified family of affine fits.

    The caller must attest that the observation means and physical targets
    are affine in all fit coordinates and that the independent Gaussian rows
    have the same known calibrated covariance across the family. Include
    all possible fine fits in family_size, including the finite model.
    `bounds(data, reference, fits, species, reactions)` supplies a pair
    (common shift, numerical error bound) in physical target units or None.
    See the precision provider guide for selection and coverage assumptions.
    """

    requested: object
    alpha: float
    family_size: int
    bounds: Callable
    calibrated_affine: bool
    strict: bool = False

    def __post_init__(self):
        if self.calibrated_affine is not True:
            raise ValueError("require affine fits with known calibrated Gaussian noise")
        if type(self.strict) is not bool or not callable(self.bounds):
            raise ValueError("require boolean strict and a physical bounds callback")
        if type(self.family_size) is not int or self.family_size < 2:
            raise ValueError("family_size must include finite and reduced fits")
        widths = np.asarray(self.requested)
        if (
            widths.ndim != 1
            or not widths.size
            or widths.dtype.kind not in "fiu"
            or not np.isfinite(widths).all()
            or np.any(widths <= 0)
        ):
            raise ValueError("requested must contain positive finite target widths")
        alpha = np.asarray(self.alpha)
        if alpha.ndim or alpha.dtype.kind != "f" or not 0 < alpha < 1:
            raise ValueError("alpha must be a probability strictly between zero and one")
        object.__setattr__(self, "requested", tuple(widths))
        object.__setattr__(self, "alpha", float(alpha))

    def half_widths(self, covariance):
        """JAX half-widths for physical covariance arrays (..., targets, targets)."""
        size = len(self.requested)
        cov = jnp.asarray(covariance)
        if cov.shape[-2:] != (size, size) or cov.dtype != jnp.float64:
            raise ValueError("expected float64 covariance aligned with physical targets")
        tail = self.alpha / (2 * self.family_size * size)
        if tail < np.finfo(float).tiny:
            raise ValueError("unresolvable Gaussian tail probability")
        return _widths(cov, tail)

    def __call__(self, data, reference, fits, species, reactions):
        # fit_partitions has already checked interior stationarity and stable
        # full rank, with all nuisance coordinates included in the target map.
        # Each joint path already contains the baseline and every parent.
        # Only the caller can count alternative paths or other datasets.
        if self.family_size < 1 + len(species) + len(reactions):
            raise ValueError("precision family_size omits a joint-path estimator")
        evidence = self.bounds(data, reference, fits, species, reactions)
        if evidence is None:
            return None
        if not isinstance(evidence, (tuple, list)) or len(evidence) != 2:
            raise ValueError("precision bounds require common and numerical vectors")
        common, numerical = evidence
        pair = (reference[-1], fits[-1])
        expected = np.stack([fit.expected for fit in pair])
        observed = np.stack([fit.observed for fit in pair])
        widths = np.asarray(self.half_widths(expected))
        # For affine predictions and fixed covariance the two information
        # matrices agree. Use the compiled covariance cross-check tolerance.
        std = np.sqrt(expected.diagonal(axis1=-2, axis2=-1))
        scale = std[:, :, None] * std[:, None, :]
        if (
            not np.isfinite(widths).all()
            or np.any(widths <= 0)
            or not np.isfinite(observed).all()
            or not np.isfinite(expected).all()
            or np.any(abs(expected - observed) > 1e-7 * scale)
        ):
            raise ValueError("precision requires consistent affine Gaussian covariance")
        return PrecisionBudget(
            requested=self.requested,
            full_half=widths[0],
            reduced_half=widths[1],
            numerical=numerical,
            common=common,
            estimable=np.ones(len(self.requested), dtype=bool),
            calibrated=True,
            simultaneous=True,
            strict=self.strict,
        )
