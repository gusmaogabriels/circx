import jax.numpy as jnp
from jax import jit
from jax.lax import cond
from functools import partial


class reactor:
    def __init__(self, mkm, mparams, theta, rhoa=1e14, w=20., q=100*1e-6/60., P=75e5, T=500., NA=6.022e23, R=8.314):
        self.mkm = mkm
        self.mparams = mparams
        self.theta = theta
        self.rhoa = rhoa
        self.w = w
        self.q = q
        self.P = P
        self.T = T
        self.NA = NA
        self.R = R

    def state_to_input(self, x):
        return x

    def design_eq(self, rates, x, args):
        raise NotImplementedError

    def ode(self, t, x, args):
        mkm = self.mkm
        mparams = self.mparams
        theta = self.theta
        max_iter = 1e3
        atol = 1e-7
        rtol = 1e-3
        rcond = 1e-38

        # 1. state_to_input: convert state vector to pssh input
        xp = self.state_to_input(x[:-1])

        # 2. initial PSSH solve
        output = mkm.pssh_xl(mparams, [xp, theta],
                             atol=atol, rtol=rtol,
                             max_iter=max_iter, second_order=False, rcond=rcond)
        # 3. predictor step: fall back to second_order if not converged
        output = cond(
            output['iterations'] == max_iter,
            lambda output: mkm.pssh_xl(mparams, [xp, theta],
                                       atol=atol, rtol=rtol,
                                       max_iter=1e1, second_order=True, rcond=rcond),
            lambda output: output,
            output,
        )

        # 4. design_eq for gas-phase update (predictor)
        h = args if args is not None else 1.
        dcobs = self.design_eq(output['rates'], x, h)

        # 5. re-solve PSSH at predicted gas state
        xp2 = self.state_to_input(
            jnp.concatenate((x[:mkm.nobs] + dcobs, x[mkm.nobs:-1]))
        )
        output = mkm.pssh_xl(mparams, [xp2, theta],
                             atol=atol, rtol=rtol,
                             max_iter=max_iter, second_order=False, rcond=rcond)
        output = cond(
            output['iterations'] == max_iter,
            lambda output: mkm.pssh_xl(mparams, [xp2, theta],
                                       atol=atol, rtol=rtol,
                                       max_iter=1e1, second_order=True, rcond=rcond),
            lambda output: output,
            output,
        )

        # 6. surface update
        dcl = output['x'][mkm.nobs:] - x[mkm.nobs:-1]

        # 7. concatenate full state derivative
        dx = jnp.concatenate((dcobs / h, dcl / h, jnp.array([jnp.sum(dcobs / h)])))
        return dx
