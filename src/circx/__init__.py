"""CIRCX: Coupled Integration, Reduction, and Constraints in JAX.

Discovery and schema validation do not initialize JAX. Numerical entry points
are imported when requested. The historical ``solve`` remains the PSSH PFR
solver. Use ``simulate`` for the ODE and semi-explicit index-one DAE problem interface.
"""
from importlib import import_module
from ._version import __version__

_EXPORTS = {
    "compile_residual_jacobian": (".mkm.inverse.fused", "compile_residual_jacobian"),
    "SpatialDiscovery": (".mkm.inverse.discovery", "SpatialDiscovery"),
    "GaussianPrecision": (".mkm.inverse.budgets", "GaussianPrecision"),
    "lump_unimolecular": (".mkm.inverse.lumping", "lump_unimolecular"),
    "hybrid_minimizer": (".mkm.inverse.hybrid", "hybrid_minimizer"),
    "KineticDiscovery": (".mkm.inverse.discovery", "KineticDiscovery"),
    "fit_partitions": (".mkm.inverse.reduction", "fit_partitions"),
    "PartitionPrediction": (".mkm.inverse.reduction", "PartitionPrediction"),
    "PrecisionBudget": (".mkm.inverse.reduction", "PrecisionBudget"),
    "AxialEvidence": (".mkm.inverse.axial", "AxialEvidence"),
    "ReductionLimits": (".mkm.inverse.reduction", "ReductionLimits"),
    "nonlinear_uncertainty": (".nonlinear", "nonlinear_uncertainty"),
    "physical_uncertainty": (".uncertainty", "physical_uncertainty"),
    "exposure_weights": (".measurements", "exposure_weights"),
    "measurement_change": (".measurements", "measurement_change"),
    "refine_measurements": (".measurements", "refine_measurements"),
    "resolve_experiment": (".resolution", "resolve_experiment"),
    "with_integrals": (".adaptive", "with_integrals"),
    "simulate_adaptive": (".adaptive", "simulate_adaptive"),
    "mass_matrix_problem": (".adaptive", "mass_matrix_problem"),
    "nondimensionalize": (".adaptive", "nondimensionalize"),
    "refine_mesh": (".core.integration.refinement", "refine_mesh"),
    "adaptive_transport": (".core.integration.adaptive_transport", "adaptive_transport"),
    "replay_transport": (".core.integration.adaptive_transport", "replay_transport"),
    "select_partition": (".mkm.selection", "select_partition"),
    "DAEProblem": ("._api", "DAEProblem"),
    "make_lumped_source": (".mkm.extent_reduction", "make_lumped_source"),
    "replay_rate_lumping": (".mkm.extent_reduction", "replay_rate_lumping"),
    "extent_balance": (".mkm.extent_reduction", "extent_balance"),
    "fit_rate_lumping": (".mkm.extent_reduction", "fit_rate_lumping"),
    "make_partition_screen": (".mkm.partition_screen", "make_partition_screen"),
    "RouteMassAction": (".mkm.routes", "RouteMassAction"),
    "chemical_dae": (".mkm.chemical_dae", "chemical_dae"),
    "make_manifold_stepper": (".mkm.manifold_steps", "make_manifold_stepper"),
    "ODEProblem": ("._api", "ODEProblem"),
    "BackwardEuler": ("._api", "BackwardEuler"),
    "simulate": ("._api", "simulate"),
    "capabilities": (".discovery", "capabilities"),
    "input_schema": (".specs", "input_schema"),
    "validate_spec": (".specs", "validate_spec"),
    "solve": (".mkm.reactors.circx_integrator", "solve"),
    "warmstart_y0": (".mkm.reactors.circx_integrator", "warmstart_y0"),
    "pssh": (".mkm.pssh", "pssh"),
    "model": (".mkm.model", "model"),
    "Mechanism": (".mkm.mechanism", "Mechanism"),
    "pssh_xl_fast": (".mkm.pssh_fast", "pssh_xl_fast"),
    "pssh_xl_auto": (".mkm.pssh_auto", "pssh_xl_auto"),
    "pssh_xl_adjoint": (".mkm.pssh_adjoint", "pssh_xl_adjoint"),
    "power_law": (".mkm.rates", "power_law"),
    "arrhenius": (".mkm.rates", "arrhenius"),
    "lhhw": (".mkm.rates", "lhhw"),
    "reactor": (".mkm.reactors.base", "reactor"),
    "pfr": (".mkm.reactors.pfr", "pfr"),
    "cstr": (".mkm.reactors.cstr", "cstr"),
    **{name: (".compilation_cache", name) for name in (
        "enable_compilation_cache", "compilation_cache_dir", "default_cache_dir", "cache_stats")},
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
