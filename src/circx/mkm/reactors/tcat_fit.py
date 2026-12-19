"""Opt in to declared CIRCX solvers through tcat_fit.axial_fit.prepare."""

from contextvars import ContextVar
from functools import partial, wraps
from hashlib import sha256
from inspect import signature
from pathlib import Path
from threading import Lock

from .tcat_declared import compile_axial_integrator

# Version the *numerical* implementation, including failure and derivative rules.
_CHEMISTRY = (
    "equilibrium",
    "desorption-equilibrium",
    "denominator-qss",
    "lump",
    "vanish",
)
_VELOCITY = ("frozen", "psu-variable")
_ACTIVE = ContextVar("circx_tcat_fit_solver", default=None)
_INSTALL_LOCK = Lock()


def _source_digest():
    # Upstream hashes tcat-fit and tcat-kinetics, but has no declaration for an
    # external solver. Hash the installed CIRCX Python sources on explicit import
    # so a local numerical change cannot reuse an upstream fit identity.
    package = Path(__file__).resolve().parents[2]
    digest = sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


SOURCE_SHA256 = _source_digest()


def solver_name(chemistry, velocity):
    """Name to pass as TCAT's hashed solver parameter."""
    if chemistry not in _CHEMISTRY:
        raise ValueError(f"unknown declared chemistry {chemistry!r}")
    if velocity not in _VELOCITY:
        raise ValueError(f"unknown bed velocity {velocity!r}")
    return f"circx-declared-v1-{chemistry}-{velocity}-{SOURCE_SHA256}"


def _compile(chemistry, velocity, /, mech, bed, grid, operators, **kwargs):
    # Registry values are positional-only so an explicit upstream velocity
    # reaches the consistency check below. Older versions omit the keyword.
    # A reference to prepare imported before registration cannot bypass this check.
    if _ACTIVE.get() != (chemistry, velocity):
        raise ValueError(
            "call tcat_fit.axial_fit.prepare after registering the CIRCX solvers"
        )
    if kwargs.pop("velocity", velocity) != velocity:
        raise ValueError(
            "TCAT's compiler velocity disagrees with the hashed solver name"
        )
    if chemistry == "desorption-equilibrium":
        from .tcat_desorption import desorption_seed

        kwargs["node_factory"] = desorption_seed(mech, operators["concentration_total"])
        chemistry = "equilibrium"
    return compile_axial_integrator(
        mech, bed, grid, operators, chemistry=chemistry, velocity=velocity, **kwargs
    )


_MODES = {solver_name(c, v): (c, v) for c in _CHEMISTRY for v in _VELOCITY}
_COMPILERS = {name: partial(_compile, *mode) for name, mode in _MODES.items()}


def register():
    """Enable CIRCX for this process. Call before starting a TCAT fit.

    TCAT dispatches its CLI and Python fits through the module's prepare function.
    Some older registries omit velocity for external compilers.
    The wrapper checks the *actual* reactor on each call, including overrides.
    Active calls carry independent context. Existing TCAT solver behavior is
    delegated unchanged. This does not modify the installed TCAT package.
    """
    from tcat_fit import axial_fit

    with _INSTALL_LOCK:
        original = axial_fit.prepare
        if getattr(original, "_circx_solver_compilers", None) is _COMPILERS:
            if all(
                axial_fit.AXIAL_SOLVERS.get(n) is fn for n, fn in _COMPILERS.items()
            ):
                return
            raise RuntimeError("TCAT solver registry changed after CIRCX registration")
        occupied = _COMPILERS.keys() & axial_fit.AXIAL_SOLVERS.keys()
        if occupied:
            raise ValueError(
                f"refusing to replace TCAT solver entries {sorted(occupied)}"
            )
        call_signature = signature(original)
        if not {"reactor", "solver"} <= call_signature.parameters.keys():
            raise TypeError(
                "TCAT prepare lacks the expected reactor and solver arguments"
            )

        @wraps(original)
        def prepare(*args, **kwargs):
            arguments = call_signature.bind(*args, **kwargs).arguments
            mode = _MODES.get(arguments.get("solver"))
            if mode is None:
                return original(*args, **kwargs)
            actual = arguments["reactor"].get("velocity", "psu-variable")
            if mode[1] != actual:
                raise ValueError(
                    f"TCAT reactor velocity {actual!r} conflicts with solver {arguments['solver']!r}"
                )
            token = _ACTIVE.set(mode)
            try:
                return original(*args, **kwargs)
            finally:
                _ACTIVE.reset(token)

        prepare._circx_solver_compilers = _COMPILERS
        axial_fit.prepare = prepare
        axial_fit.AXIAL_SOLVERS.update(_COMPILERS)


if __name__ == "__main__":
    from tcat_fit._entry import fit_main

    register()
    raise SystemExit(fit_main())


def _inventory_plugin(mech, bed, grid, operators, velocity, rate_basis, **options):
    import jax

    if not jax.config.x64_enabled:
        raise ValueError("CIRCX inventory plugins require JAX_ENABLE_X64=1")
    return compile_axial_integrator(
        mech, bed, grid, operators, velocity=velocity, rate_basis=rate_basis,
        scheme="inventory", **options
    )


def compile_finite(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for fully kinetic declarations."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5,
    )


def compile_finite_guarded(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for compensated finite-inventory mass action."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5, rate_precision="guarded",
        quadratic_retry=True,
    )


def compile_finite_adaptive(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for adaptive finite-inventory mass action."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5, rate_precision="adaptive",
        quadratic_retry=True,
    )


def compile_equilibrium_startup(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for dissociation with a fixed, refined startup."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="equilibrium", startup_refinement=(24, 8)
    )


def compile_finite_weno5z(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for finite chemistry with weno5z inventory transport."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5,
        inventory_stencil="weno5z",
    )


def compile_finite_oweno3(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for finite chemistry with oweno3 inventory transport."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5,
        inventory_stencil="oweno3",
    )


def compile_finite_smooth_koren(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for finite chemistry with smooth_koren inventory transport."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5,
        inventory_stencil="smooth_koren",
    )


def compile_finite_muscl_outlet(mech, bed, grid, operators, *, velocity, rate_basis):
    """TCAT entry point for finite chemistry with muscl_outlet inventory transport."""
    return _inventory_plugin(
        mech, bed, grid, operators, velocity, rate_basis,
        chemistry="finite", startup_seed=True, transport_target=.5,
        inventory_stencil="muscl_outlet",
    )
