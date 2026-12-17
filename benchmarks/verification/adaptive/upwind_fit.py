"""Same noiseless measurements across transport formulas and meshes."""

import json
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize_scalar
from tcat_kinetics import mechanism, thermo_model
from tcat_fit.joint import default_start
from examples.tcat.run import experiment
from examples.tcat.bed_example import bridge


def main():
    mech, run = experiment()
    model = thermo_model.build_from_spec(mech, [run])
    start = default_start(model)
    i = model.names.index("dHact_k1")
    truth = start[i] + 2.0
    print("truth", truth, "JAX", jax.__version__)
    times = np.arange(1, 100) * 0.01

    def prepare(n, dt, smooth):
        config = dict(
            mechanism.spec_reactor(mech), nodes=n, velocity="psu-variable", convection="upwind2"
        )
        ready = bridge.prepare(mech, config, run, dt, scaled=False, limited=True, smooth=smooth)
        assert ready.grid.n_nodes == n
        return ready

    base = prepare(11, 0.004, False)

    def predictor(n, dt, smooth):
        ready = prepare(n, dt, smooth)
        # Same piecewise linear forcing table on all finer clocks.
        inlet = jnp.array(
            np.stack(
                [np.interp(ready.times, base.times, a) for a in np.array(base.inlet).T], axis=1
            )
        )
        ix = np.array([mech.gas.index(a) for a in ["CO", "CO2"]])

        def pred(v):
            params = jnp.asarray(start).at[i].set(v)
            k = 10.0 ** model.log10_constants(params, run.temperature_K, model.gas_terms[0])
            signals = np.asarray(ready.outlet.all(k, inlet, ready.theta0, ready.c0))
            assert np.isfinite(signals).all()
            return np.stack([np.interp(times, ready.times, signals[:, j]) for j in ix], axis=1)

        return pred

    rows = []
    ref = predictor(41, 0.001, True)(truth)
    weights = np.ptp(ref, axis=0)
    assert weights.min() > 0
    print("reference smooth_muscl 41 1 ms spans", weights)
    for n, ms, scheme in [
        (11, 4, False),
        (11, 4, True),
        (11, 4, "smooth_upwind2"),
        (21, 4, "smooth_upwind2"),
        (41, 4, "smooth_upwind2"),
        (41, 2, "smooth_upwind2"),
        (41, 1, "smooth_upwind2"),
    ]:
        pred = predictor(n, ms * 0.001, scheme)

        def cost(v):
            return np.mean(((pred(v) - ref) / weights) ** 2)

        err = pred(truth) - ref
        result = minimize_scalar(cost, method="bounded", bounds=(59, 65), options={"xatol": 1.0e-6})
        assert result.success and 59.001 < result.x < 64.999
        assert min(cost(result.x + 0.001), cost(result.x - 0.001)) > result.fun
        name = "smooth_muscl" if scheme is True else scheme or "limited_upwind2"
        row = dict(
            scheme=name,
            nodes=n,
            step_ms=ms,
            enthalpy_kj_mol=float(result.x),
            max_ppm=(abs(err).max(axis=0) * 1e6).tolist(),
            rms=float(np.sqrt(result.fun)),
            raw_rms=float(np.sqrt(np.mean((err / weights) ** 2))),
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        rows.append(row)
    assert abs(rows[-1]["enthalpy_kj_mol"] - truth) < 0.01


if __name__ == "__main__":
    main()
