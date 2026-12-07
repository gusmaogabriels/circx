import jax.numpy as jnp


def fillzeros(size, pv):
    vec = jnp.zeros([size, 1])
    if len(pv) == 2 and pv[0] * pv[1] > 0:
        pv[1] = -pv[1]
    for p in pv:
        vec = vec.at[jnp.abs(p) - 1, 0].add(jnp.sign(p))
    return vec


def getpv(vec, v0):
    pv = []
    for p in [-1, 1]:
        #for _ in jnp.where(p*mkm.Url[v0,i]>=0)[0]:
        for _ in jnp.where(jnp.sign(vec[v0]) == p)[0]:
            pv += [p * (v0[_] + 1)]
    return pv


def get_splits(vec):
    #print(v0,i)
    def in_loop(v0, i):
        if len(v0) <= 2:
            return fillzeros(len(vec), getpv(vec[:, i], v0))
        else:
            #print(2)
            return jnp.hstack([fillzeros(len(vec), getpv(vec[:, i], v0))] + [jnp.vstack(in_loop(v0[jnp.where(p * vec[v0, i] >= 0)[0]], i + 1)) for p in (1, -1)])
    ss = in_loop(jnp.arange(len(vec)), 0)
    ss = ss[:, jnp.where(jnp.abs(ss).sum(axis=0) > 1)[0]]
    return ss[:, jnp.where(jnp.abs(ss).sum(axis=0) != jnp.abs(ss.sum(axis=0)))[0]]
