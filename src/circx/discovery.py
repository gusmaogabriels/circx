"""Cheap, versioned discovery. No numerical runtime import."""
from ._version import __version__


def capabilities():
    return {
        "schema_version": "1", "package": "circx", "version": __version__,
        "release_status": "pre-1.0" if __version__.startswith("0.") else "1.0 or later",
        "python": {
            "simulate": {"problem": "ODEProblem", "problems": ["ODEProblem", "DAEProblem"],
                         "state": "flat real vector",
                         "DAEProblem": {"form": "regular semi-explicit index-one",
                                        "state_order": ["differential", "algebraic"],
                                        "initialization": "require_consistent"},
                         "methods": ["BackwardEuler"], "adaptive": False,
                         "derivatives": ["JVP", "VJP"],
                         "derivative_scope": "accepted regular implicit roots",
                         "hessian_qualified": False},
            "simulate_adaptive": {"problems": ["ODEProblem", "DAEProblem"],
                                  "method": "host grid bisection with supplied breakpoints",
                                  "derivatives": "replay with simulate on the selected grid"},
            "exposure_weights": {"response": "point or rectangular average of a linear interpolant"},
            "measurement_change": {"metric": "whitened record and optional linearized refit"},
            "refine_measurements": {"grid": "one-dimensional", "target": "optional scalar"},
            "resolve_experiment": {"grid": "space and time", "reductions": "optional screened replays"},
            "refine_mesh": {"grid": "one-dimensional nested coordinates"},
            "adaptive_transport": {"schemes": ["upwind1", "upwind2", "muscl", "smooth_muscl", "smooth_upwind2"],
                                   "boundaries": ["periodic", "mirrored"],
                                   "derivatives": "replay_transport"},
            "select_partition": {"method": "local screening and finite-rate replay"},
            "chemical_dae": {"partition": "user-selected, fixed",
                             "species_constraint": "pseudo-steady state",
                             "reaction_constraint": "partial equilibrium",
                             "integrator": "simulate"},
            "make_manifold_stepper": {
                "problems": ["ODEProblem", "DAEProblem", "chemical_dae partition"],
                "method": "displacement-limited backward Euler", "default_loop": "while",
                "loops": {"while": ["JVP"], "bounded": ["JVP", "VJP"]},
                "derivative_scope": "regular successful trajectory with fixed chemical partition",
                "static_budget": "max_attempts per observation interval"},
            "solve": {"problem": "legacy surface-PSSH PFR", "retained": True}},
        "registered_models": ["damped_oscillator", "gas_batch", "gas_cstr"],
        "commands": ["capabilities", "schema", "validate", "simulate", "feedback", "skill"],
        "feedback": {"automatic_upload": False, "network_destination": None},
        "unsupported_in_general_interface": ["arbitrary DAE", "automatic PDE discretization",
                                             "events", "adaptive local truncation-error control"],
    }
