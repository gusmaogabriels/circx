"""Full-space backward Euler and reduced derivatives on discopt's native tape."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def make_runner(case, t, z, obs_indices, target, sigma):
    """Prepare native discopt for ten directional log rates and a 7-field bed."""
    import discopt.modeling as dm
    from chemistry import feed_values, initial_state, node_rhs

    n = case["cells"]
    if len(z) != n:
        raise ValueError("Grid and declared number of finite volumes differ")
    initial = np.asarray(initial_state(case), dtype=float)
    if initial.shape != (n, 7):
        raise ValueError("Expected three gas concentrations and four adsorbate coverages")

    def make_rates(parameters):
        rates = tuple(dm.exp(p) for p in parameters)

        def evaluate(time, state):
            inlet = feed_values(float(time))
            nodes = [state[j*7:(j+1)*7] for j in range(n)]
            out = []
            for j, center in enumerate(nodes):
                left = nodes[j-1] if j else center
                right = nodes[j+1] if j+1 < n else center
                out.extend(node_rhs(left, center, right, inlet, rates, case,
                                    j == 0, j == n-1))
            return out

        return evaluate

    return _transcribe(t, initial, 10, make_rates, obs_indices, target, sigma)


def _transcribe(times, initial, nparams, make_rhs, obs_indices, target, sigma):
    """Transcribe a node-major MOL field with a fixed, parameter-independent IC.

    make_rhs(parameter_expressions)(time, flat_symbolic_state) returns flat node-major
    expressions. The initial guess repeats the prescribed IC for every time.
    """
    import discopt.modeling as dm
    from discopt.dae import ContinuousSet, FDBuilder
    from discopt.export._common import variable_flat_offsets
    from discopt.solver import _make_evaluator

    times = np.asarray(times, dtype=float)
    initial = np.asarray(initial, dtype=float)
    obs = np.asarray(obs_indices)
    target = np.asarray(target, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all() or initial.ndim != 2
            or not np.isfinite(initial).all() or nparams < 1):
        raise ValueError("Expected increasing time grid and finite node-major initial states")
    nt = times.size
    nx, ns = initial.shape
    nstate = initial.size
    if (obs.ndim != 2 or obs.shape[1] != 3 or not np.issubdtype(obs.dtype, np.integer)
            or np.any(obs < 0) or np.any(obs >= (nt, nx, ns))
            or target.shape != (len(obs),) or not np.isfinite(target).all()
            or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Invalid observation indices, target vector or noise level")

    model = dm.Model("co_oxidation_axial")
    param = model.continuous("log_kinetic_parameter", shape=(nparams,))
    rhs = make_rhs([param[i] for i in range(nparams)])
    time_set = ContinuousSet("t", bounds=(times[0], times[-1]), nfe=nt - 1, ncp=1,
                             element_boundaries=times)
    fd = FDBuilder(model, time_set, method="backward")
    fd.add_state("field", n_components=nstate, initial=initial.ravel())

    def equations(t, states, algebraics, controls):
        return {"field": rhs(t, states["field"])}

    fd.set_ode(equations)
    field = fd.discretize()["field"]
    terms = [((field[int(it), int(ix*ns+isp)] - float(y)) / sigma)**2
             for (it, ix, isp), y in zip(obs, target, strict=True)]
    model.minimize(0.5*dm.sum(terms) if terms else 0.0)
    tape = _make_evaluator(model)
    if type(tape).__name__ != "TapeNLPEvaluator" or tape.is_gauss_newton:
        raise RuntimeError("The native exact discopt Rust AD tape is required")
    if (tape.n_constraints, tape.n_variables) != ((nt-1)*nstate, nt*nstate+nparams):
        raise RuntimeError("Unexpected discopt backward-Euler system shape")
    offsets = variable_flat_offsets(model)
    p = offsets[id(param)] + np.arange(nparams)
    state_columns = (offsets[id(field)] + np.arange(nt*nstate)).reshape(nt, nx, ns)
    u = state_columns[1:].ravel()
    obs_columns = state_columns[tuple(obs.T)]
    lower = tape.hessian_structure()
    if not np.all(lower[0] >= lower[1]):
        raise RuntimeError("Expected lower-triangular native Hessian structure")
    tape.jacobian_structure()
    guess = np.tile(initial.ravel(), (nt, 1))
    solver_options = dict(tol=1e-10, constr_viol_tol=1e-10, acceptable_iter=0,
                          print_level=0, max_iter=120, bound_relax_factor=0.0)

    def run(theta, level="objective", audit=False):
        if level not in ("objective", "gradient", "gn", "hessian"):
            raise ValueError(f"Unknown derivative tier {level!r}")
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (nparams,) or not np.isfinite(theta).all():
            raise ValueError("Expected finite kinetic coordinates in declared order")
        with param.fixed(theta):
            result = model.solve(solver="pounce", initial_solution={field: guess.copy(), param: theta},
                                 time_limit=120, pounce_options=solver_options)
        if result.algorithm_route != "pounce:nlp" or result.status != "local_optimal" or not result.x:
            raise RuntimeError(f"POUNCE failed: {result.status}, {result.error}")
        history = np.asarray(result.value(field), dtype=float).reshape(nt, nx, ns)
        if not np.isfinite(history).all():
            raise ArithmeticError("POUNCE returned a nonfinite history")
        predicted = history[tuple(obs.T)]
        residual = (predicted - target)/sigma
        loss = float(0.5 * (residual @ residual))
        out = {"history": history, "predicted": predicted, "loss": loss}
        reported_defect = (result.kkt or {}).get("primal_infeasibility_unscaled")
        if reported_defect is None or not np.isfinite(reported_defect) or reported_defect > 1e-8:
            raise ArithmeticError(f"POUNCE constraint violation {reported_defect}")
        run.last_diagnostics = {"status": result.status, "route": result.algorithm_route,
                                "max_reported_rate_defect": float(reported_defect)}
        if level == "objective" and not audit:
            return out
        values = np.empty(tape.n_variables)
        values[p] = theta
        values[state_columns] = history
        if audit:
            np.testing.assert_allclose(history[0], initial, rtol=0, atol=1e-12)
            np.testing.assert_allclose(tape.evaluate_objective(values), loss, rtol=1e-10, atol=1e-10)
            defect = float(np.max(np.abs(tape.evaluate_constraints(values))))
            run.last_diagnostics["max_tape_rate_defect"] = defect
            if defect > 1e-8:
                raise ArithmeticError(f"Native backward-Euler rate defect {defect}")
        if level == "objective":
            return out
        # c(u,p)=0, c_u du/dp=-c_p and c_u.T lambda=-f_u.
        jac = tape.evaluate_sparse_jacobian(values)
        jac_u = jac[:, u].tocsc()
        jac_p = jac[:, p].tocsc()
        factor = splu(jac_u)
        full_gradient = tape.evaluate_gradient(values)
        adjoint = factor.solve(-full_gradient[u], trans="T")
        out["gradient"] = full_gradient[p] + jac_p.T @ adjoint
        if level == "gradient":
            return out
        tangent = np.zeros((tape.n_variables, nparams))
        tangent[p] = np.eye(nparams)
        tangent[u] = factor.solve(-jac_p.toarray())
        observation_jacobian = tangent[obs_columns] / sigma
        out["gn"] = observation_jacobian.T @ observation_jacobian
        if audit:
            np.testing.assert_allclose(observation_jacobian.T @ residual, out["gradient"],
                                       rtol=5e-9, atol=1e-8)
        if level == "hessian":
            h_data = tape.evaluate_hessian_values(values, 1.0, adjoint)
            tri = sparse.coo_matrix((h_data, lower), shape=(tape.n_variables, tape.n_variables)).tocsr()
            lagrangian = tri + sparse.tril(tri, k=-1).T
            out["hessian"] = tangent.T @ (lagrangian @ tangent)
        return out

    run.last_diagnostics = {}
    return run
