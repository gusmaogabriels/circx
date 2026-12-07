"""Shared configuration for the circx V&V benchmark suite.

CRITICAL: JAX float64 must be enabled before any circx import. It is OFF by
default in a bare environment; running the numerical gates in float32 would make
every kappa~1e22 result meaningless (this exact trap bit the project once).
"""
import os
import sys

# Enforce float64 for the whole suite, before jax is imported anywhere.
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest

# Make the repo root and benchmarks/ importable (matches existing tests).
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_ROOT, os.path.join(_ROOT, "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

REPO_ROOT = _ROOT


@pytest.fixture(scope="session", autouse=True)
def _require_float64():
    """Fail loudly if float64 is not actually active."""
    assert jax.config.jax_enable_x64, "JAX x64 is OFF — numerical gates require float64"
    x = jax.numpy.array(1.0)
    assert x.dtype == np.float64, f"expected float64, got {x.dtype}"


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


def pytest_report_header(config):
    return (f"circx V&V suite | JAX {jax.__version__} | x64={jax.config.jax_enable_x64} "
            f"| default dtype float64")

# exclude shelved-integrator tests archived under benchmarks/_archive/
collect_ignore_glob = ["_archive/*"]
