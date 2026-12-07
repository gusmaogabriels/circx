import jax.numpy as jnp

from circx.mkm.reactors.base import reactor


class pfr(reactor):
    def state_to_input(self, x):
        # n2p: molar flows -> partial pressures (bar) for gas, pass surface coverages through
        ng = x[:self.mkm.nobs]
        n = jnp.sum(ng)
        return jnp.concatenate(((ng / n) * self.P / 1e5, x[self.mkm.nobs:]))

    def design_eq(self, rates, x, args):
        # PFR: d(molar_flow)/d(catalyst_mass) = (rhoa/NA) * rates[:nobs]
        h = args if args is not None else 1.
        dcobs = h * (self.rhoa / self.NA) * rates[:self.mkm.nobs]
        return dcobs
