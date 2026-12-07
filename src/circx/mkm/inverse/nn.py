from functools import partial

from jax import random, numpy as jnp, jit, vmap
from jax.lax import Precision
from jax.nn import sigmoid

from circx.core.decomposition.simplex import normtrig


# ---------------------------------------------------------------------------
# Weight initialisation
# ---------------------------------------------------------------------------

def random_layer_pars(m: int, n: int, m0: int, key: random.PRNGKey,
                      scale: float = 1e-2, columns: bool = False,
                      bias: bool = True, unit: bool = False) -> jnp.array:
    """Generate parameters (W, b) for a single dense layer: n -> m."""
    w_key, b_key = random.split(key)
    if unit:
        n -= 1
    if bias:
        if columns:
            return (scale * random.normal(w_key, (n, m)),
                    scale * random.normal(b_key, (n, m0)))
        else:
            return (scale * random.normal(w_key, (n, m)),
                    scale * random.normal(b_key, (n,)))
    else:
        return (scale * random.normal(w_key, (n, m)),)


def init_network_pars(sizes: list, key: random.PRNGKey, scale: float,
                      columns: bool = False, bias: bool = True,
                      unit: bool = False) -> list:
    """Initialise all layers for a fully-connected network with layer widths
    given by *sizes*."""
    keys = random.split(key, len(sizes))
    return [random_layer_pars(m, n, sizes[0], k, scale, columns, bias, unit)
            for m, n, k in zip(sizes[:-1], sizes[1:], keys[:])]


# ---------------------------------------------------------------------------
# FFNN forward pass
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(2, 3, 4, 5))
def state(params: list, x: jnp.array, act_funs: list,
          bias: bool = True, unit: bool = False,
          col: bool = False) -> jnp.array:
    """Evaluate a fully-connected neural network.

    Parameters
    ----------
    params   : list of (W, b) tuples, one per layer
    x        : input vector
    act_funs : list of activation functions (one per hidden layer)
    bias     : whether layers include a bias term
    unit     : whether to apply normtrig simplex projection after each hidden
               layer activation
    col      : when *unit* is True, treat the activation as a column vector
               before projecting and reshape back
    """
    y = x
    if bias:
        for i, (w, b) in enumerate(params[:-1]):
            outputs = jnp.dot(w, y, precision=Precision.HIGHEST) + b
            y = act_funs[i](outputs)
            if unit:
                if col:
                    y = normtrig(y.flatten(), [], 0.).reshape(-1, 1)
                else:
                    y = normtrig(y, [], 0.)
        final_w, final_b = params[-1]
        y = jnp.dot(final_w, y, precision=Precision.HIGHEST) + final_b
    else:
        for i, (w,) in enumerate(params[:-1]):
            outputs = jnp.dot(w, y, precision=Precision.HIGHEST)
            y = act_funs[i](outputs)
            if unit:
                if col:
                    y = normtrig(y.flatten(), [], 0.).reshape(-1, 1)
                else:
                    y = normtrig(y, [], 0.)
        final_w, = params[-1]
        y = jnp.dot(final_w, y, precision=Precision.HIGHEST)
    return y


vstate = vmap(state, in_axes=(None, 0, None, None, None, None))


# ---------------------------------------------------------------------------
# Boundary-condition enforcement operators
# ---------------------------------------------------------------------------

class NnC:
    """FFNN wrapper that enforces a Dirichlet boundary condition via tanh
    damping: output = x0 + (net(t) - x0) * (t - t0).

    Parameters
    ----------
    bc : (t0, x0) tuple — initial time and initial state vector
    """

    def __init__(self, bc):
        self.bc = bc

    def constraints(self, x, t):
        t0, x0 = self.bc
        return x0 + (x - x0) * (t - t0)


class NnCn:
    """FFNN wrapper that projects the network output onto the probability
    simplex using trigonometric coordinates (normtrig), ignoring any
    Dirichlet condition."""

    def constraints(self, x, t):
        x_cov_ = jnp.sin(jnp.concatenate((x, jnp.array([0.]))))**2
        x_cov  = 1. - x_cov_
        for _ in range(len(x_cov)):
            x_cov *= jnp.concatenate((jnp.array([1.] * (_ + 1)),
                                      x_cov_[:-(  _ + 1)]))
        return x_cov


class NnCnBc(NnC):
    """FFNN wrapper combining tanh Dirichlet BC enforcement with trigonometric
    simplex projection.  The initial angular coordinates are back-computed
    from the supplied initial state *x0*.

    Parameters
    ----------
    bc : (t0, x0) tuple — initial time and initial state vector
    """

    def __init__(self, bc):
        super().__init__(bc)
        ang0 = []
        for _ in range(len(self.bc[1]) - 1):
            den = jnp.prod(jnp.array(
                [jnp.sin(ang0[ix])**2. for ix in range(_)]
            )) if _ > 0 else jnp.array(1.)
            if den != 0.:
                ang0 += [jnp.arcsin(jnp.sqrt(1. - self.bc[1][_] / den))]
            else:
                ang0 += [jnp.array(jnp.pi / 2.)]
        self.bc_ang = [self.bc[0], jnp.array(ang0)]

    def constraints(self, x, t):
        t0, x0 = self.bc_ang
        x      = x0 + jnp.tanh((t - t0)) * (x - x0)
        x_cov_ = jnp.sin(jnp.concatenate((x, jnp.array([0.]))))**2
        x_cov  = 1. - x_cov_
        for _ in range(len(x_cov)):
            x_cov *= jnp.concatenate((jnp.array([1.] * (_ + 1)),
                                      x_cov_[:-(  _ + 1)]))
        return x_cov
