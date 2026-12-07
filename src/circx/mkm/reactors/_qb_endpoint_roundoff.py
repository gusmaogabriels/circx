"""Binary64 consistency of two evaluations of u + b@X.

For s stage terms, N=2s+4 covers each component's products, sum, addition,
and a counting margin. With unit roundoff e=2^-53 and gamma=Ne/(1-Ne),
4*gamma*(abs(u)+abs(b)@abs(X)) covers both normal-arithmetic evaluations,
positive-magnitude underestimation and bound rounding. The underflow term
follows the sampled replay certificate and refuses nonfinite bounds.
This bounds arithmetic with the SAME stage increments; it is not a nonlinear
root uniqueness or gradient accuracy certificate. Original root/replay source
and full trajectory derivative checks remain required.
"""
import math
import jax.numpy as jnp
from jax import lax

def endpoint_replay_consistent(start, weights, increments, actual, expected):
    if (increments.ndim!=2 or weights.shape!=(increments.shape[0],)
            or start.shape!=(increments.shape[1],) or actual.shape!=start.shape
            or expected.shape!=start.shape):
        raise ValueError('Endpoint replay needs compatible vector/matrix data')
    values=(start,weights,increments,actual,expected)
    if any(x.dtype!=jnp.float64 for x in values):raise TypeError('Binary64 required')
    start,weights,increments,actual,expected=map(lax.stop_gradient,values)
    count=2*increments.shape[0]+4;unit=2.**-53
    if count*unit>=1./8:raise ValueError('Operation count exceeds bound contract')
    gamma=math.nextafter(count*unit/(1.-count*unit),math.inf)
    positive=jnp.abs(start)+jnp.abs(weights)@jnp.abs(increments)
    gain=jnp.maximum(1.,jnp.max(jnp.abs(weights)))*jnp.maximum(1.,jnp.max(jnp.abs(increments),axis=0))
    bound=4.*gamma*positive+16.*count*jnp.finfo(jnp.float64).tiny*gain
    bound=jnp.nextafter(bound,jnp.full_like(bound,jnp.inf));difference=jnp.abs(actual-expected)
    valid=jnp.all(jnp.isfinite(jnp.concatenate([x.reshape(-1) for x in (*values,positive,gain,bound,difference)])))
    return valid&jnp.all(difference<=bound)
