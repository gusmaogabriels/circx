"""Time dense and Schur Radau3 paths on a synthetic 41-node bed.

From the repository root with the test extras installed, run
python -m benchmarks.verification.adaptive.bed_timing
"""

import time
import numpy as np, jax, jax.numpy as j
from circx.mkm.reactors import qb_ode
from circx.mkm.reactors.tcat_full import build_full_model
from tests.test_smooth_full_transport import _case

jax.config.update("jax_enable_x64", True)


def setup(n):
    mech, bed, grid, ops = _case()
    grid.n_nodes = n
    ops["gradient"] = np.zeros((n - 1, n))
    mech.adsorbates = tuple("A*" + str(i) for i in range(4))
    mech.steps = tuple(
        dict(step, products={i: 1}) if step["products"] else dict(step, reactants={i: 1})
        for i in range(4)
        for step in mech.steps
    )
    model = build_full_model(mech, bed, grid, ops, transport="smooth_upwind2")
    t = np.linspace(0, 0.1, 6)
    inlet = j.tile(j.array([0.12, 0.02]), (len(t), 1))
    args = (j.array([0.20, 0.30, 0.10]), j.array(t), inlet)
    z = j.linspace(0.0, 1.0, n)
    c = j.stack([0.12 + 0.04 * z, 0.02 + 0.002 * z], axis=1)
    state = model.pack(c[1:], (0.10 + 0.01 * z)[:, None] * j.array([[0.08, 0.12, 0.25, 0.55]]))
    return t, model, args, state


def trajectory(n, newton, stage, ad, kind="dense", complex_mode="realified", tol=1.0e-8):
    t, model, args, state = setup(n)
    layout = model.schur_layout()

    def run(p):
        params = (args[0] * j.exp(p), *args[1:])
        f = lambda x: model.rhs(0.0, x, params)
        check = lambda tau, x: model.admissible(tau, x, params)
        solve = qb_ode.build_integrator(
            f,
            jax.jacfwd(f),
            model.state_size,
            method="radau3",
            mode="embedded_radau",
            saveat=t,
            step_times=t[1:],
            stage_ad="implicit",
            stage_jacobian="blocks",
            controller_ad="frozen",
            rtol=tol,
            atol=tol * 0.01,
            max_steps=128,
            admissible=check,
            linear_solver=kind,
            newton_complex_mode=complex_mode,
            newton_linear_layout=layout if newton else None,
            stage_linear_solve=layout.lift_stages(3).solve if stage else None,
            trajectory_ad="discrete_vjp" if ad == "reverse" else "forward",
        )
        out = solve(state, 0.0, 0.1, 0.01)
        return out["ys"], out["finished"], out["n_accepted"], out["n_rejected"]

    seed = j.array([0.2, -0.4, 0.7])

    def objective(p):
        y, valid, a, r = run(p)
        return (y * j.arange(y.size).reshape(y.shape) / y.size).sum(), (y, valid, a, r)

    if ad == "reverse":
        fn = jax.value_and_grad(objective, has_aux=True)
    elif ad == "forward":

        def fn(p):
            y, d, extra = jax.jvp(objective, (p,), (seed,), has_aux=True)
            return (y, extra), d
    else:
        fn = lambda p: (objective(p), None)
    return jax.jit(fn)


def launch(f, x):
    return jax.block_until_ready(f(x))


def timed(n, reps):
    options = {
        "full_dense": (False, False, "dense", "realified"),
        "full_schur": (True, True, "dense", "realified"),
        "stage_dense": (False, False, "stage", "realified"),
        "stage_schur": (True, True, "stage", "native"),
    }
    calls = {}
    v = j.zeros(3)
    seed = j.array([0.2, -0.4, 0.7])
    adtypes = ("value", "forward", "reverse")
    print(jax.__version__, jax.default_backend(), n, reps, flush=True)
    for ad in adtypes:
        for name, (newton, stages, kind, mode) in options.items():
            f = trajectory(n, newton, stages, ad, kind, mode)
            t0 = time.perf_counter()
            built = f.lower(v).compile()
            cold = time.perf_counter() - t0
            calls[ad, name] = built
            ((obj, (states, valid, acc, rej)), grad) = launch(built, v)
            assert bool(valid)
            if (ad, name) == ("value", "full_dense"):
                base = np.asarray(states)
            if ad == "reverse" and name == "full_dense":
                basegrad = np.asarray(grad)
            err = float(np.max(abs(base - np.asarray(states))))
            assert err < 1e-11
            if ad == "value":
                h = 1e-4
                fd = (launch(built, h * seed)[0][0] - launch(built, -h * seed)[0][0]) / (2 * h)
                if name == "full_dense":
                    basefd = float(fd)
                d = float(fd)
            elif ad == "forward":
                d = float(grad)
                if name == "full_dense":
                    basejvp = d
            else:
                d = float(grad @ seed)
                assert np.max(abs(np.asarray(grad) - basegrad)) < 1e-10
            print(
                name,
                ad,
                "compiled_s",
                round(cold, 5),
                "max_delta",
                err,
                "direction",
                d,
                "fd_gap",
                abs(basefd - d),
                "steps",
                acc,
                rej,
                flush=True,
            )
            assert abs(d - basefd) < 1e-7
            if ad != "value":
                assert abs(d - basejvp) < 1e-10
    rng = np.random.default_rng(122)
    times = {k: [] for k in calls}
    keys = list(calls)
    for _ in range(reps + 2):
        rng.shuffle(keys)
        for key in keys:
            start = time.perf_counter()
            launch(calls[key], v)
            times[key].append(1000 * (time.perf_counter() - start))
    for ad in adtypes:
        for name in options:
            y = times[ad, name][2:]
            print(
                ad,
                name,
                "ms median p25 p75",
                *[round(val, 5) for val in np.percentile(y, [50, 25, 75])],
                flush=True,
            )


if __name__ == "__main__":
    timed(41, 13)
