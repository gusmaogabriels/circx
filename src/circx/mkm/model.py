from jax import random, numpy as jnp, jit, vmap, jacfwd, pmap, ops
from jax.lax import Precision, scan
from functools import partial

from circx.core.decomposition.svd import get_svd, decompose_stoichiometry
from circx.core.decomposition.eigen import secondary_decompositions


# A helper function to randomly initialize weights and biases
# for a dense neural network layer
def random_model_params(m, key, scale=1e-2):
    #w_key, b_key = random.split(key)
    #print(tuple(scale * random.normal(key, (m, 1))))
    return (scale * random.normal(key, (m,)))#, scale * random.normal(b_key, (n,))

def init_model_params(size, key, scale):
    key = random.split(key,2)[-1]
    return [random_model_params(s, key, scale) for s in size]

def mdiff_state(batched_state,params,t):
    i = jnp.arange(len(t[0]))
    #return (jacobian(batched_state,argnums=1)(params,t)[i,:,i,0])
    return [jnp.nan_to_num(_[i,:,i,:]) for s,_ in enumerate(jacfwd(lambda t : batched_state(params,t))(t))]
    #return jnp.nan_to_num(jacfwd(lambda t : batched_state(params,t))(t)[i,:,i,:])

def mdiff_params(batched_state,params,t):
    i = jnp.arange(len(t[0]))
    #return (jacobian(batched_state,argnums=1)(params,t)[i,:,i,0])
    #return [jnp.nan_to_num(_[i,:,i,:]) for s,_ in enumerate(jacfwd(lambda params : batched_state(params,t))(params))]
    return [jnp.nan_to_num(_) for s,_ in enumerate(jacfwd(lambda params : batched_state(params,t))(params))]
    #return jnp.nan_to_num(jacfwd(lambda params : batched_state(params,t))(params))
    #return jnp.nan_to_num(jacfwd(lambda params : batched_state(params,t))(params)[i,:,i,:])


class model(object):

    def __init__(self, stoich, nobs=None, model_scale=0.0001, usepmap=False):
        self.nobs = nobs
        self.prec  = prec = 1e-12
        self.__randkey__ = random.PRNGKey(0)
        self.M = jnp.array(stoich)
        self.maxorder = jnp.max(-self.M)
        self._fcore_cached = self._build_fcore()   # concrete build, pre-JIT

        for k,v in get_svd(self.M).items():
            setattr(self,k,v)

        self.Pr  = self.Ur.dot(self.Ur.T)
        self.Pn  = self.Un.dot(self.Un.T)

        if self.nobs is not None:
            decomp = decompose_stoichiometry(self.M, self.nobs, prec=self.prec)
            for k,v in decomp.items():
                if k != 'svd_pssh':
                    setattr(self, k, v)
                else:
                    for k2,v2 in v.items():
                        setattr(self, k2+'_pssh', v2)

            sec = secondary_decompositions(
                {'Uro': self.Uro, 'Url': self.Url, 'Uno': self.Uno, 'Unl': self.Unl},
                prec=prec
            )
            for name, d in sec.items():
                setattr(self, name+'r', d['Ur'])
                setattr(self, name+'n', d['Un'])
                setattr(self, name+'r_', d['Ur_'])
                setattr(self, name+'n_', d['Un_'])

        self.theta_ref = 298.15*8.316455e-3

        # Precompute E tensor for quadratic form in AUGMENTED space.
        # x_tilde = [x; 1]  (n_sp+1 dimensional)
        #
        # For each reaction j, the rate r_j = k_j * prod(x_s^|nu_sj|)
        # With at-most-2nd-order kinetics:
        #   - order 2 (two reactants l,m):  r = k * x_l * x_m
        #     -> E[j, l, m] = 0.5, E[j, m, l] = 0.5
        #   - order 2 (one reactant l, coeff -2):  r = k * x_l^2
        #     -> E[j, l, l] = 1.0
        #   - order 1 (one reactant l, coeff -1):  r = k * x_l
        #     -> E[j, l, n_sp] = 0.5, E[j, n_sp, l] = 0.5
        #     (uses the augmented "1" component)
        #   - order 0 (no reactants):  r = k
        #     -> E[j, n_sp, n_sp] = 1.0
        #
        import numpy as _np
        n_sp_, n_rxn_ = self.M.shape
        n_aug = n_sp_ + 1  # augmented dimension
        E = _np.zeros((n_rxn_, n_aug, n_aug))
        M_np = _np.array(self.M)
        # Columns the quadratic form CANNOT hold (total order > 2).  They must
        # be RECORDED, not silently dropped: _E_tensor is built here in
        # __init__, so raising would make model()/pssh() unconstructible for
        # both shipped flagship mechanisms (ethylene drops 5 of 34 columns,
        # CO2 drops 1 of 50).  The raise lives in build_K_tensor / r_quadratic
        # -- the only consumers -- so the failure is loud where a WRONG NUMBER
        # would otherwise be returned.
        E_dropped_cols = []
        for j in range(n_rxn_):
            idx = _np.where(M_np[:, j] < 0)[0]
            orders = -M_np[idx, j] if len(idx) > 0 else _np.array([])
            total_order = int(orders.sum()) if len(orders) > 0 else 0

            if total_order == 0:
                # zeroth order: r = k
                E[j, n_sp_, n_sp_] = 1.0
            elif total_order == 1:
                # first order: r = k * x_l  ->  x_tilde^T (e_l e_{n+1}^T) x_tilde
                l = idx[0]
                E[j, l, n_sp_] = 0.5
                E[j, n_sp_, l] = 0.5
            elif total_order == 2:
                if len(idx) == 1:
                    # one species with coeff -2: r = k * x_l^2
                    E[j, idx[0], idx[0]] = 1.0
                else:
                    # two species each coeff -1: r = k * x_l * x_m
                    E[j, idx[0], idx[1]] = 0.5
                    E[j, idx[1], idx[0]] = 0.5
            else:
                # Higher order: NOT representable as a quadratic form, even in
                # the augmented space (x_tilde = [x; 1] buys a constant and a
                # linear term, not a cubic one).  The comment that used to sit
                # here -- "shouldn't happen for elementary reactions" -- is
                # FALSE for this repo's own shipped mechanisms: ethylene has
                # columns of total order 3, 6, 6, 7, 7 (lumped, not
                # elementary) and CO2 has one of order 3.  Record; the
                # consumers raise.
                E_dropped_cols.append(j)
        self._E_tensor = jnp.array(E)
        self._E_dropped_cols = tuple(E_dropped_cols)
        self._E_dropped_orders = tuple(
            int((-M_np[M_np[:, j] < 0, j]).sum()) for j in E_dropped_cols
        )
        self._n_aug = n_aug

        self.omega = [[_[1] for _ in p] for p in [list(filter(lambda x : x[0]<0,zip(c,range(len(c))))) for c in self.M.T]]
        self.params = init_model_params([self.M.shape[1]], self.__randkey__, model_scale)
        if usepmap:
            #self.batched_eval = jit(pmap(self.single_eval,in_axes=(None,0)))
            self.batched_eval = jit(pmap(self.single_eval,in_axes=(None,0)))
            self.batched_r    = jit(pmap(self.r,in_axes=(None,0)))
        else:
            self.batched_eval = jit(vmap(self.single_eval,in_axes=(None,0)))
            self.batched_r    = jit(vmap(self.r,in_axes=(None,0)))
        self.diff_eval   = jit(lambda params, t : mdiff_state(self.batched_eval,params,t))
        self.diff_r      = jit(lambda params, t : mdiff_state(self.batched_r,params,t))
        self.diff_params = jit(lambda params, t : mdiff_params(self.batched_eval,params,t))

    def _build_fcore(self):
        """custom_jvp-wrapped masked-product rate basis.

        primal  : identical to the historical scan-of-masked-prod expression.
        tangent : f_j * sum_s ro_sj * xdot_s / x_safe_s  (ro = -M*(M<0),
                  x_safe = where(x>0, x, 1)) -- the same zero-species
                  convention as _analytical_dr_dx. At an exactly-zero
                  reactant f_j = 0, so the contribution is 0 (dead reactions
                  stay dead under differentiation), finite on every platform,
                  unlike jnp.prod's own VJP (prod/x_i = 0/0)."""
        import jax as _jax
        M = self.M
        maxorder = self.maxorder
        ro = -M * (M < 0)

        @_jax.custom_jvp
        def fcore(x):
            return scan(lambda _, i: [i, jnp.prod(x.reshape(-1,1)*(M+i<0), where=(M+i<0), axis=0)],
                        0, jnp.arange(0, maxorder))[1].prod(axis=0)

        @fcore.defjvp
        def fcore_jvp(primals, tangents):
            # Mirrors _analytical_dr_dx exactly: standard branch
            # d f_j/d x_s = f_j * ro_sj / x_s for x_s > eps, and the
            # eps-branch f_eps_j * ro_sj / x_eps_s at (near-)zero species --
            # which recovers the prod-of-the-others derivative that Newton
            # needs for adsorption onto depleted species, while remaining
            # finite (unlike jnp.prod's own prod/x_i = 0/0 rule).
            x, = primals
            xdot, = tangents
            eps = 1e-30
            fval = fcore(x)
            x_eps = jnp.maximum(x, eps)
            f_eps = fcore(x_eps)
            w_std = jnp.where(x > eps, xdot / x_eps, 0.0)
            w_eps = jnp.where(x > eps, 0.0, xdot / x_eps)
            tang = fval * (ro.T @ w_std) + f_eps * (ro.T @ w_eps)
            return fval, tang

        return fcore

    @partial(jit, static_argnums=(0))
    def f(self,batch):
        if len(batch) == 2:
            x, theta = batch
        else:
            x, = batch
        #return jnp.array([jnp.prod(jnp.array([jnp.power(x[s],-self.M[s,_]) for s in self.omega[_]])) for _ in range(self.M.shape[1])])
        #return jnp.power(x,(-self.M*(self.M<0))).prod(axis=0)
        #return fori_loop(0,-jnp.min(self.M),lambda i, psi: psi*jnp.product(x.reshape(-1,1)*(self.M+i<0),where=(self.M+i<0),axis=0),jnp.ones(self.M.shape[1]))
        # DIFFERENTIATION SAFETY via custom_jvp (_build_fcore): primal is the
        # exact original masked product (forward bitwise-unchanged); tangent
        # uses the analytical convention f * (ro . xdot/x_safe), finite at
        # exactly-zero species because f itself vanishes there. jnp.prod's
        # own VJP evaluates prod(x)/x_i = 0/0 = NaN at a zero factor
        # (observed: CO2 gradient all-NaN on linux after the depletion front,
        # finite on macOS via denormal survivors).
        return self._fcore_cached(x)

    @partial(jit, static_argnums=(0))
    def k(self, mparams, batch):
        logk, = mparams
        return jnp.exp(logk)

    @partial(jit, static_argnums=(0))
    def r(self, mparams, batch):
        return self.k(mparams, batch)*self.f(batch)

    @partial(jit, static_argnums=(0))
    def single_eval(self, mparams, batch):
        return jnp.dot(self.M,self.r(mparams,batch),precision=Precision.HIGHEST)

    # ── Quadratic form: x_dot_i = x^T K_i x ─────────────────────────
    #
    # Original:  x_dot = M r(x)  where  r_j = k_j * prod(x_s^|nu_sj|)
    #
    # For at-most-2nd-order kinetics, each r_j = k_j * x_l * x_m
    # where l,m are the reactant indices (from jnp.where(M[:,j] < 0)).
    #
    # Rewrite:  r_j = k_j * x^T (e_l^j  e_m^j^T) x
    #
    # Then:  x_dot_i = sum_j M_ij * k_j * x^T (e_l^j e_m^j^T) x
    #                = x^T [ sum_j k_j M_ij e_l^j e_m^j^T ] x
    #                = x^T  K_i  x
    #
    # where K_i = sum_j k_j * M_ij * e_l^j (e_m^j)^T
    #
    # Stack into 3-tensor: K[i,l,m] = sum_j k_j M_ij d(l,l^j) d(m,m^j)
    # so  x_dot_i = x^T K[i,:,:] x
    #
    # K depends only on T (via k(T)), not on x.  Precompute once per T.

    def build_K_tensor(self, mparams):
        """Build 3-tensor K[i,l,m] in augmented space.

        x_tilde = [x; 1]  (n_sp+1 dim)
        x_dot_i = x_tilde^T  K[i]  x_tilde

        One single K (n_sp, n_aug, n_aug) handles all reaction orders:
        - 2nd order (A+B): E[j, l, m] = 0.5 (symmetrized)
        - 2nd order (2A):  E[j, l, l] = 1.0
        - 1st order (A):   E[j, l, n_sp] = E[j, n_sp, l] = 0.5
        - 0th order:       E[j, n_sp, n_sp] = 1.0

        K[i,l,m] = sum_j k_j * M[i,j] * E[j,l,m]
        K depends only on T (via k(T)), not on x.
        """
        if self._E_dropped_cols:
            raise ValueError(
                f"model.build_K_tensor: the augmented quadratic form cannot "
                f"represent reaction columns {tuple(self._E_dropped_cols)} "
                f"(total orders {tuple(self._E_dropped_orders)} > 2), so "
                f"_E_tensor is ZERO there and K would silently omit them. "
                f"MEASURED on the shipped mechanisms: ethylene drops 5 of 34 "
                f"columns and r_quadratic is then wrong by max|diff| 5.58e+09 "
                f"on max|M@r| 5.58e+09 (100 percent); CO2 drops 1 of 50 and is "
                f"wrong by 1.757e+03 on 1.614e+06. Use "
                f"circx.mkm.htensor.build_ktensor_general for the general "
                f"route, or model.single_eval for the direct power law."
            )
        k_vals = self.k(mparams, None)
        return jnp.einsum('ij,j,jlm->ilm', self.M, k_vals, self._E_tensor)

    @partial(jit, static_argnums=(0))
    def r_quadratic(self, mparams, batch):
        """x_dot via quadratic form: x_dot_i = x_tilde^T K[i] x_tilde.

        x_tilde = [x; 1] — augmented with 1 to handle all orders.
        One single K tensor, one einsum. Equivalent to single_eval.
        """
        if len(batch) == 2:
            x, theta = batch
        else:
            x, = batch
        x_tilde = jnp.append(x, 1.0)
        K = self.build_K_tensor(mparams)
        return jnp.einsum('l,ilm,m->i', x_tilde, K, x_tilde)

    @partial(jit, static_argnums=(0))
    def __call__(self,batch):
        return self.batched_eval(self.params,batch)


@partial(jit, static_argnums=(2,))
def sp_matmul(a, b, shape):
    assert b.ndim == 2
    indexes, values = a
    rows, cols = indexes
    in_ = b.take(cols, axis=0)
    prod = in_*values[:, None]
    res = ops.segment_sum(prod, rows, shape)
    return res
