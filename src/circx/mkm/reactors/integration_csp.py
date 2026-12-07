"""Compatibility imports for the circx integrator.

The single circx integrator now lives in
``circx.mkm.reactors.circx_integrator``. This module re-exports its public
API, including ``solve`` and ``warmstart_y0``.

Importing from this path emits a ``DeprecationWarning``. Update imports to
``from circx.mkm.reactors.circx_integrator import solve, warmstart_y0``.
"""
import warnings as _warnings

from .circx_integrator import *  # noqa: F401,F403
from .circx_integrator import solve, warmstart_y0  # noqa: F401

_warnings.warn(
    "circx.mkm.reactors.integration_csp is deprecated; import from "
    "circx.mkm.reactors.circx_integrator instead.",
    DeprecationWarning,
    stacklevel=2,
)
