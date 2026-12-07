from jax import numpy as jnp
from functools import partial
from jax import jit

from circx.mkm.model import model


class power_law(model):
    pass


class arrhenius(model):

    @partial(jit, static_argnums=(0))
    def k(self, m_params, batch):
        x, rtheta = batch
        return jnp.exp(-jnp.exp(m_params['b']) / rtheta - (jnp.exp(m_params['c']) - jnp.exp(-m_params['c'])) / self.theta_ref)


class lhhw(model):

    @partial(jit, static_argnums=(0))
    def r(self, m_params, batch):
        x, rtheta = batch
        theta = rtheta * 8.316455e-3 * 1e-3
        w_ = (self.M[:, :] != 0) * jnp.sign(self.M[:, :])
        eps = 1e-18
        activations = jnp.log(x + eps)

        for i, (wf, wr, b, c) in enumerate(m_params[0][:-1]):
            rfwd = jnp.exp(jnp.dot((jnp.exp(wf)) * (-w_ * (w_ < 0)).T, activations))
            rrev = jnp.exp(jnp.dot((jnp.exp(wr)) * (w_ * (w_ > 0)).T, activations) + (-b / theta + c))

        final_w, final_weq, final_b, final_c = m_params[0][-1]

        kf = jnp.exp(-final_b / theta + final_c)
        rfwd = rfwd * kf

        activations_ = activations
        for i, ((w, b, c), w2) in enumerate(m_params[1][:-1]):
            activations_ = jnp.dot(w + 1., activations_) + (-b / theta + c)
            outputs_r = jnp.exp(activations_)
            activations_ = jnp.log(1 + jnp.dot(jnp.exp(w2), outputs_r))

        final_w_ = m_params[1][-1][0]
        y_ = jnp.dot(jnp.exp(final_w_), activations_)

        num = rfwd - rrev
        den = jnp.exp(y_)
        return num / den
