"""Temporarily register one axial compiler in a dedicated Python process."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import circx
from tcat_fit import axial_fit

from .coox_scaling import compile_scaled_coox
from .tcat_declared import compile_axial_integrator


def source_hash():
    digest = sha256()
    for root in (Path(circx.__file__).resolve().parent, Path(__file__).resolve().parent):
        digest.update(root.name.encode() + b"\0")
        for file in sorted(root.rglob("*.py")):
            digest.update(file.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(file.read_bytes()).digest())
    return digest.hexdigest()


SOURCE = source_hash()


@contextmanager
def registered(expected_velocity, *, scaled, limited=False, smooth=False):
    if expected_velocity not in ("frozen", "psu-variable"):
        raise ValueError("unsupported velocity")
    kind = "scaled" if scaled else "inventory"
    if limited:
        kind += "-limited"
    if smooth:
        kind += "-smooth-upwind2" if smooth == "smooth_upwind2" else "-smooth"
    name = f"coox-{kind}-{expected_velocity}-{SOURCE}"

    def compiler(mech, bed, grid, operators, *, velocity, rate_basis):
        if velocity != expected_velocity:
            raise ValueError("velocity differs from the registered configuration")
        if not scaled:
            return compile_axial_integrator(
                mech,
                bed,
                grid,
                operators,
                velocity=velocity,
                rate_basis=rate_basis,
                limited=limited, smooth=smooth,
            )
        solve = compile_scaled_coox(
            mech,
            bed,
            grid,
            operators,
            velocity=velocity,
            rate_basis=rate_basis,
            limited=limited, smooth=smooth,
        )
        gas = tuple(mech.gas)

        def outlet(k, inlet, theta0, c0, species):
            return solve.outlet(k, inlet, theta0, c0)[:, gas.index(species)]

        outlet.all = solve.outlet
        outlet.with_certificate = solve.outlet.with_certificate
        return solve, outlet

    registry = axial_fit.AXIAL_SOLVERS
    if registry.setdefault(name, compiler) is not compiler:
        raise RuntimeError(f"solver already registered: {name}")
    try:
        yield name
    finally:
        if registry.get(name) is compiler:
            del registry[name]


def prepare(mech, reactor, run, dt, *, scaled=True, limited=False, smooth=False):
    with registered(reactor["velocity"], scaled=scaled, limited=limited, smooth=smooth) as name:
        return axial_fit.prepare(mech, reactor, run, dt, solver=name)
