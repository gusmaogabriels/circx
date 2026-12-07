import jax.numpy as jnp
from jax import jit
from jax.lax import scan
from jax.nn import relu
from functools import partial


@partial(jit, static_argnums=())
def normtrig(x, t, offset):
    # y = sigmoid(x+offset)
    # y_ = sigmoid(-(x+offset))
    y = jnp.sin(x) ** 2
    y_ = jnp.cos(x) ** 2
    _sin = jnp.concatenate((jnp.array([1.]), y))
    _cos = jnp.concatenate((y_, jnp.array([1.])))   #jnp.concatenate((1-y,jnp.array([1.])))
    return jnp.cumprod(_sin) * _cos


@partial(jit, static_argnums=())
def inormtrig(x, t, offset):
    #return jnp.nan_to_num(jnp.log(jnp.reciprocal(jnp.reciprocal(scan(lambda sig, x_ : (sig-x_, 1-x_/(sig+prec)),1,(x-offset)[:-1])[1]-prec)-1)+prec),-jnp.inf)
    #return jnp.nan_to_num(jnp.log(jnp.nan_to_num(jnp.reciprocal(jnp.nan_to_num(jnp.reciprocal(scan(lambda sig, x_ : (sig-x_, 1-jnp.nan_to_num(x_/(sig),0.)),1,(x)[:-1])[1]),1.)-1),0.)),-jnp.inf)#-offset
    return jnp.arccos(1. - 2 * (scan(lambda sin2, x_: (relu(sin2 - x_), relu(1 - jnp.nan_to_num(x_ / (sin2), 0.))), 1, x[:-1])[1])) / 2.
