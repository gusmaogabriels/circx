import jax.numpy as jnp

from circx.mkm.reactors.base import reactor


class cstr(reactor):
    def __init__(self, mkm, mparams, theta, tau, x_in=None, **kwargs):
        super().__init__(mkm, mparams, theta, **kwargs)
        self.tau = tau
        self.x_in = x_in  # callable x_in(t) or None

    def state_to_input(self, x):
        # concentrations directly as state
        return x

    def design_eq(self, rates, x, args):
        # CSTR: dC/dt = rates[:nobs] + (C_in - C) / tau
        nobs = self.mkm.nobs
        h = args if args is not None else 1.
        if self.x_in is not None:
            x_in_val = self.x_in(args) if callable(self.x_in) else self.x_in
            convective = (x_in_val[:nobs] - x[:nobs]) / self.tau
        else:
            convective = -x[:nobs] / self.tau
        dcobs = h * ((self.rhoa / self.NA) * rates[:nobs] + convective)
        return dcobs
