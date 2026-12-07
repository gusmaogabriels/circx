import numpy as np
from jax import numpy as jnp, jit, vmap, jacfwd, jacrev, custom_vjp, lax
from jax.lax import while_loop, scan, fori_loop, Precision, cond
from jax.nn import sigmoid
from jax.scipy.special import logit
from functools import partial

from circx.mkm.model import model
from circx.core.decomposition.eigen import coupling_operator, csp_pointers, constraint_matrices
from circx.core.decomposition.splits import get_splits
from circx.core.decomposition.simplex import inormtrig


# ----------------------------------------------------------------------
# MECH-150: per-site (per-pool) balance.
#
# A surface with P distinct site pools carries P independent balances
# (sum_{i in pool p} theta_i = c_p), not one.  Closing with a single global
# sum(theta)=1 leaves the reduced Jacobian short by exactly (P-1) columns:
# the production LU path then RAISES ("inconsistent size for core dimension"),
# and the lstsq fallback silently returns the reference divided by the pool
# count -- measured pool sums 0.25/0.25/0.25/0.25 on a 4-pool model, with the
# scale-free residual reading LOWER at that wrong answer than at the true root.
#
# `site_reduce` (nl, nl-P) is its own dual: it reduces Jacobian columns AND
# reconstructs the eliminated increments.  `pool_indicator` (P, nl) normalises
# each pool independently.  Both are static (built in pssh.__init__).
#
# Every helper below keeps the single-pool path as a STATIC Python branch on
# mkm.n_pools, so P == 1 executes the original expression unchanged and is
# bit-identical.  Pool count is structural and known at trace time, so this
# costs nothing and needs no re-baselining of existing benchmark numbers.
# ----------------------------------------------------------------------

def _site_reduce_cols(mkm, J):
    """Eliminate one column per site pool from a Jacobian block."""
    if mkm.n_pools == 1:
        return J[:, :-1] - J[:, -1:]
    return jnp.dot(J, mkm.site_reduce, precision=Precision.HIGHEST)


def _site_close_incr(mkm, d):
    """Reconstruct the eliminated coverage increment, one per site pool."""
    if mkm.n_pools == 1:
        return jnp.concatenate((d, -jnp.array([jnp.sum(d)])))
    return jnp.dot(mkm.site_reduce, d, precision=Precision.HIGHEST)


def _site_normalize(mkm, xlc):
    """Normalise each site pool to its own capacity (per-site normalization).

    A pool whose coverages have all been clipped to zero is an ABSORBING state:
    ``0 * capacity / max(0, 1e-30)`` is 0, so the pool stays dead for every
    later iteration and the function silently returns a vector that violates
    its own postcondition (sum over pool p must equal c_p, never 0).

    That is inherited from the single-pool expression, but it only became
    reachable when the per-site reduction made ``linsolve="solve"`` formable on
    multi-pool models: measured on the 4-pool Rh(211) ideal model, the whole
    21-vector collapsed to exactly 0.0 at 4/37 descriptor points (n_iter=7) and
    11/37 (n_iter=100), on the FIRST iteration rather than by drift.

    A dead pool is therefore restored to a uniform distribution over its own
    members, which satisfies the postcondition and lets the iteration escape.
    Pools are handled independently, so one dead pool does not disturb another.
    Healthy pools take the original expression unchanged and are bit-identical.
    """
    if mkm.n_pools == 1:
        tot = jnp.sum(xlc)
        return jnp.where(tot > 0,
                         xlc / jnp.maximum(tot, 1e-30),
                         jnp.full(xlc.shape, 1.0 / xlc.shape[0], xlc.dtype))
    P = mkm.pool_indicator
    sums = jnp.dot(P, xlc, precision=Precision.HIGHEST)
    alive = sums > 0
    scale = jnp.dot(P.T,
                    jnp.where(alive,
                              mkm.site_capacity / jnp.maximum(sums, 1e-30),
                              0.0),
                    precision=Precision.HIGHEST)
    revive = jnp.dot(P.T,
                     jnp.where(alive, 0.0,
                               mkm.site_capacity / jnp.sum(P, axis=1)),
                     precision=Precision.HIGHEST)
    return xlc * scale + revive


class pssh(model):

    def __init__(self, stoich, sps, model_scale=0.0001, usepmap=False, fnormalized=False,
                 interaction=None):
        self.sites = {x[0] : dict(filter(lambda s : s[1].endswith(x[1]), enumerate(sps))) for x in dict(filter(lambda x : x[1].startswith('*'), enumerate(sps))).items()}
        self.gas = list(filter(lambda x : x[1].split('_')[1]=='g', enumerate(sps)))
        self.pgas = jnp.array([_[0] for _ in self.gas], dtype=jnp.int32)
        self.psites = jnp.concatenate([jnp.array(list(_.keys()), dtype=jnp.int32) for _ in self.sites.values()])
        self.pgl = jnp.concatenate((self.pgas,self.psites))
        self.sps = [sps[_] for _ in self.pgl]
        self.pgli = jnp.argsort(self.pgl)
        self.isites = [[self.pgli[x]-len(self.gas),self.pgli[jnp.array(list(filter(lambda y : y!=x, self.sites[x].keys())), dtype=jnp.int32)]-len(self.gas)] for x in self.sites.keys()]
        # --- MECH-150: per-site (per-pool) balance machinery -------------
        # self.isites has existed since the first commit with its only consumer
        # commented out (below), so every solver closed the coverage update with
        # ONE global sum(theta)=1.  Measured consequence on a 3-pool model handed
        # its own true root: pool sums 0.333333/0.333333/0.333334 instead of
        # 1/1/1, three species driven to exactly 0.0, while the scale-free
        # residual read 1.181e-16 -- LOWER than the 4.431e-16 at the true root.
        #
        # Two static operators replace the three hard-coded single-pool steps:
        #   site_reduce    (nl, nl-n_pools)  column reduction AND increment
        #                                    reconstruction (it is its own dual)
        #   pool_indicator (n_pools, nl)     per-pool normalisation
        # Pivot is the free site of each pool (isites[p][0]).  The pivot choice
        # was measured not to affect accuracy: swapping last-member for
        # largest-coverage moved max abs error 9.037e-05 -> 9.408e-05.
        self.n_pools = len(self.isites)
        _nl = len(self.psites)
        _E = np.zeros((_nl, _nl - self.n_pools))
        _P = np.zeros((self.n_pools, _nl))
        _col = 0
        for _p, (_piv, _others) in enumerate(self.isites):
            _piv = int(_piv)
            _P[_p, _piv] = 1.0
            for _m in np.asarray(_others).reshape(-1):
                _m = int(_m)
                _P[_p, _m] = 1.0
                _E[_m, _col] = 1.0
                _E[_piv, _col] = -1.0
                _col += 1
        assert _col == _nl - self.n_pools, (_col, _nl, self.n_pools)
        self.site_reduce = jnp.asarray(_E)
        self.pool_indicator = jnp.asarray(_P)
        self.site_capacity = jnp.ones(self.n_pools)
        super(pssh,self).__init__(stoich[self.pgl], len(self.gas), model_scale=0.0001, usepmap=False)
        self.dpssh = jacfwd(lambda mparams, xg, _xl, theta, outter : self.pssh_res(mparams,xg,_xl,theta,outter),argnums=2)
        self.d2pssh = jacrev(jacfwd(lambda mparams, xg, _xl, theta, outter : self.pssh_res(mparams,xg,_xl,theta,outter),argnums=2),argnums=2)
        self.dpssh2 = jacfwd(lambda mparams, xg, _xl, theta, outter : self.pssh_res2(mparams,xg,_xl,theta,outter),argnums=2)
        self.d2pssh2 = jacrev(jacfwd(lambda mparams, xg, _xl, theta, outter : self.pssh_res2(mparams,xg,_xl,theta,outter),argnums=2),argnums=2)
        self.offset = inormtrig(jnp.ones(len(self.M[self.nobs:,:]))/len(self.M[self.nobs:,:]),0,0)
        u,s,vt = jnp.linalg.svd(self.Url)
        f=u[:,:sum(s>self.prec)]
        #self.A = f.T.dot(self.Ur[self.nobs:,:]).dot(self.S).dot(self.Vr[:,:len(self.S)].T)
        # e,p = jnp.linalg.eigh(A)
        # A_ = p[:,(e>1e-12)]
        A = coupling_operator(self.Vro, self.Vnl, self.Vno)
        e,p = jnp.linalg.eigh(A)
        self.Vi = p[:,jnp.abs(e)>1e-12]
        self.A, self.B = constraint_matrices(self.Vrl, self.Vi)
        self.ss = get_splits(self.Url)
        self.fnormalized = fnormalized
        if self.fnormalized:
            self.sxl = jit(lambda xl_ : jnp.prod(sigmoid(self.ss*xl_.reshape(1,-1)),where=self.ss!=0,axis=1))
        else:
            self.sxl = jit(lambda xl_ : xl_)

        # --- MECH-150 consistency check: the two halves must agree ----------
        # Site conservation is a LEFT-NULL-SPACE property.  Sites are conserved
        # reaction-by-reaction, so for every pool p, 1_p^T M_surf == 0 exactly
        # (measured 0.0e+00, not "small").  A surface with P pools therefore has
        # P independent conservation vectors and rank(M_surf) = n_surf - P, so
        # the SVD-derived constraint operator carries exactly n_surf - P rows.
        # MEASURED:  ethylene 14/1 -> 13 | co2 18/1 -> 17
        #            ORR       9/2 ->  7 | Rh(211) 18/3 -> 15
        #
        # The SVD discovers all P conservation laws on its own and never assumed
        # a single site pool.  The historical defect was that the COVERAGE
        # CLOSURE hard-coded ONE balance, producing n_surf - 1 reduced columns
        # against these n_surf - P rows -- short by exactly (P - 1).  On Rh(211)
        # that is 17 columns against 15 rows: jnp.linalg.solve raised, and the
        # lstsq fallback silently returned the min-norm solution of the
        # underdetermined system, i.e. the answer divided by the pool count.
        #
        # This assert ties the two halves together permanently.  If it ever
        # fires, the decomposition and the site partition disagree about how
        # many conservation laws this mechanism has -- fix that, do not relax it.
        _arows = self.A.shape[0]
        _expect = len(self.psites) - self.n_pools
        assert _arows == _expect, (
            "site-balance/decomposition mismatch: constraint operator A has %d "
            "rows but the %d site pool(s) over %d surface species imply %d. "
            "The per-site reduction produces %d columns, so the reduced system "
            "would not be square." % (_arows, self.n_pools, len(self.psites),
                                      _expect, _expect))

        # --- optional coverage-dependent thermochemistry (OFF by default) ---
        # interaction is None -> a STATIC branch everywhere, bit-identical to
        # the non-interacting code.  See circx/mkm/interactions.py.
        self.interaction = interaction
        if interaction is not None:
            interaction.bind(np.asarray(self.M), self.nobs)
            interaction.check_reversibility()

    # ------------------------------------------------------------------
    # VALUE-based hash/eq.
    #
    # reactors/circx_integrator._scan_solve is @partial(jit, static_argnums=(0,...))
    # with the mechanism as static arg 0, so JAX HASHES this object to key its
    # compilation cache. With Python's default identity hash, a bit-identical
    # mechanism rebuilt in the same process is a cache MISS and silently
    # recompiles the whole scan: measured 0.265 s instead of 0.052 s, a 5x
    # penalty that is invisible because the answer is unchanged.
    #
    # Hashing by value is safe here because every other attribute
    # (sites, gas, pgl, sps, isites, A, B, ss, offset, sxl, the jacfwd closures)
    # is derived deterministically from these three in __init__, and no pssh
    # instance is mutated after construction anywhere in the tree --
    # Mechanism.add_reactions() mutates the Mechanism and then builds a FRESH
    # pssh from the updated stoichiometry.
    #
    # If that ever stops being true -- if any field reaching the traced
    # computation is set or changed after __init__ -- this becomes a silent
    # correctness bug (a wrong cached program reused), not a slow path. Add the
    # new field to the key below, or delete these two methods.
    def _cache_key(self):
        it = self.__dict__.get("interaction")
        ikey = None if it is None else (
            bytes(np.asarray(it.eps, dtype=np.float64).tobytes()),
            bytes(np.asarray(it.beta, dtype=np.float64).tobytes()),
            float(it.RT))
        return (bytes(np.asarray(self.M, dtype=np.float64).tobytes()),
                tuple(self.sps), bool(self.fnormalized), int(self.nobs), ikey)

    def __hash__(self):
        # NB: use __dict__ directly, NOT getattr(self, ..., default). A missing
        # attribute sends getattr through the class's __getattr__, which hashes
        # self -> infinite recursion. __dict__ bypasses the descriptor protocol.
        h = self.__dict__.get("_hash_cache")
        if h is None:
            h = hash(self._cache_key())
            self.__dict__["_hash_cache"] = h
        return h

    def __eq__(self, other):
        if other is self:
            return True
        if not isinstance(other, pssh):
            return NotImplemented
        return self._cache_key() == other._cache_key()

    @partial(jit, static_argnums=(0))
    def _get_sigz(self,ix,qxl,m_,sigz):
        return cond(sigz<0,
                lambda sigz, ix : cond(jnp.logical_and(jnp.sum(jnp.abs(m_)>self.prec)==2, jnp.abs(jnp.sum(m_.split(2)[0][ix]+m_.split(2)[1][ix]))<self.prec),\
                    lambda ix : sigmoid(qxl*jnp.reciprocal(m_[ix])),
                    lambda ix : cond(jnp.sum((jnp.abs(m_)>self.prec)*1)==1,
                            lambda ix : jnp.exp(qxl*jnp.reciprocal(m_[ix])),\
                            lambda ix: -1., ix), ix),
                    lambda sigz, ix : sigz,
                    sigz, ix)

    @partial(jit, static_argnums=(0))
    def get_sigz(self,qxl0,m,sigz):
        ml ,mr = m.split(2,axis=1)
        mask = (sigz>=0)*1.
        mask_p = -(((ml.dot(-((mask*sigz+1*(-(1*(mask-1)))==0)*1)+1)+mr.dot(-((1.-mask*sigz)*1)+1))>0)*1)+1
        # print('sigz',sigz,mask)
        # print('jnp.log(mask*sigz+1*(-(mask-1)))',jnp.log(mask*sigz+1*(-(mask-1))))
        # print('jnp.log(1.-mask*sigz)',jnp.log(1.-mask*sigz))
        qxl = ((qxl0 - (ml.dot(jnp.nan_to_num(jnp.log(mask*sigz+1*(-(mask-1))),neginf=0)) +\
                        mr.dot(jnp.nan_to_num(jnp.log(1.-mask*sigz),neginf=0)))))
        m_ = jnp.diag((sigz<0)*1).dot(m).dot(jnp.diag(jnp.tile((sigz<0)*1,2)))
        return vmap(self._get_sigz,in_axes=(0,0,0,0))(jnp.arange(qxl0.shape[0]),qxl,m_,sigz), m_

    @partial(jit, static_argnums=(0))
    def sxli(self,xl,maxiter=None):
        if maxiter is None:
            maxiter = len(self.Vrl)
        if self.fnormalized:
            m = jnp.hstack((self.ss*(self.ss>0),-self.ss*(self.ss<0)))
            #q,r = jnp.linalg.qr(m.split(2,axis=1)[0])
            q = jnp.linalg.pinv(m.split(2,axis=1)[0]).T
            qxl = q.T.dot(jnp.log(jnp.maximum(xl, 1e-30)))
            m = q.T.dot(m)
            sigz = -1.*jnp.ones(len(m))
            return jnp.nan_to_num(logit(while_loop(lambda isigz: jnp.logical_and(jnp.any(isigz[1]<0),isigz[0]<maxiter),
                lambda isigz: (isigz[0]+1, self.get_sigz(qxl,m,isigz[1])[0]),
                (0,sigz))[1]),posinf=self.prec**-1/1e12,neginf=-self.prec**-1/1e12)
        else:
            return xl

    @partial(jit, static_argnums=(0,5))
    def pssh_res(self, mparams, xg, _xl, theta, outter=True):
        #return self.Vrl.T.dot(self.r(mparams,[jnp.concatenate((xg,normtrig(_xl,0.,0.))),theta]),precision=Precision.HIGHEST)
        #return jnp.hstack((self.Vrl,)).T.dot(self.r(mparams,[jnp.concatenate((xg,normtrig(_xl,0.,self.offset))),theta]),precision=Precision.HIGHEST)
        #return self.A.dot(self.r(mparams,[jnp.concatenate((xg,normtrig(_xl,0.,self.offset))),theta]),precision=Precision.HIGHEST)
        r = self.r(mparams,[jnp.concatenate((xg,self.sxl(_xl))),theta])
        if outter:
            return self.A.dot(r,precision=Precision.HIGHEST)
        else:
            return self.B.dot(r,precision=Precision.HIGHEST)
    @partial(jit, static_argnums=(0,5))
    def pssh_res2(self, mparams, xg, _xl, theta, mode='oputput'):
        return jnp.mean(self.pssh_res(mparams, xg, _xl, theta, mode)**2)

    # @partial(jit, static_argnums=(0,5,6))
    # def upd_xl(self,mparams,xg,xl0,theta,h=1.,rcond=1e-36):
    #     dpssh = self.dpssh(mparams,xg,xl0,theta)
    #     #dpssh = dpssh[:,:-1]-dpssh[:,-1:]
    #     dpssh = jnp.hstack([dpssh[:,ss]-dpssh[:,[s]] for s,ss in self.isites])
    #     dxl = jnp.linalg.pinv(dpssh,rcond).dot(-self.pssh_res(mparams, xg, xl0, theta),precision=Precision.HIGHEST)
    #     xl = jnp.concatenate([jnp.concatenate((jnp.array([xl0[s]])-h*jnp.sum(dxl[ss-i-1]),xl0[ss]+h*dxl[ss-i-1])) for i,(s,ss) in enumerate(self.isites)])
    #     return xl#*(xl>0)/jnp.sum(xl*(xl>0))

    @partial(jit, static_argnums=(0,5,6,7))
    def upd_xl(self,mparams_,xg,xl0,theta,h=1.,rcond=1e-36,second_order=False):
        #_xl0 = inormtrig(xl0,0,self.offset)
        _xl0 = xl0
        mparams = [mparams_[0]-jnp.max(mparams_[0])]+mparams_[1:]
        dpsshA = self.dpssh(mparams,xg,_xl0,theta,outter=True)
        dpsshB = self.dpssh(mparams,xg,_xl0,theta,outter=False)
        if not self.fnormalized:
            dpsshA = _site_reduce_cols(self, dpsshA)
            dpsshB = _site_reduce_cols(self, dpsshB)
        resA = self.pssh_res(mparams, xg, _xl0, theta, outter=True)
        resB = self.pssh_res(mparams, xg, _xl0, theta, outter=False)
        sc = jnp.max(dpsshA+dpsshB)/2.+1.
        #_dxl = jnp.linalg.pinv(dpssh/sc,rcond).dot(-res/sc,precision=Precision.HIGHEST)
        _dxlA = jnp.linalg.pinv((dpsshA)/sc,rcond).dot(-(resA)/sc,precision=Precision.HIGHEST)
        _dxlB = jnp.linalg.pinv((dpsshB)/sc,rcond).dot(-(resB)/sc,precision=Precision.HIGHEST)
        _dxl = (_dxlA+_dxlB)/2.
        if second_order:
            d2psshA = self.d2pssh(mparams,xg,_xl0,theta,outter=True)
            d2psshB = self.d2pssh(mparams,xg,_xl0,theta,outter=False)
            if not self.fnormalized:
                fred = vmap(lambda x : _site_reduce_cols(self, x.T))
                d2psshA = fred(fred(d2psshA))
                d2psshB = fred(fred(d2psshB))
            _dxlA = jnp.linalg.pinv((dpsshA+0.5*vmap(lambda x,y :jnp.dot(x,y,precision=Precision.HIGHEST),in_axes=(None,0))(_dxl,d2psshA))/(dpsshA.max(axis=1).reshape(-1,1)+1),rcond).dot(-resA/(dpsshA.max(axis=1)+1),precision=Precision.HIGHEST)
            _dxlB = jnp.linalg.pinv((dpsshB+0.5*vmap(lambda x,y :jnp.dot(x,y,precision=Precision.HIGHEST),in_axes=(None,0))(_dxl,d2psshB))/(dpsshB.max(axis=1).reshape(-1,1)+1),rcond).dot(-resB/(dpsshB.max(axis=1)+1),precision=Precision.HIGHEST)
            _dxl = (_dxlA+_dxlB)/2.
        if not self.fnormalized:
            _dxl = _site_close_incr(self, _dxl)
        _xl = _xl0 + h*_dxl
        #return normtrig(_xl,0.,self.offset), dpssh, _xl0, _dxl, _xl, res#*(xl>0)/jnp.sum(xl*(xl>0))
        if not self.fnormalized:
            _xl = _site_normalize(self, _xl*(_xl>0)*(_xl<=1)+1*(_xl>1))
        return _xl, [dpsshA, dpsshB], _xl0, _dxl, _xl, [resA, resB]#*(xl>0)/jnp.sum(xl*(xl>0))

    @partial(jit, static_argnums=(0))
    def k(self, mparams, batch):
        """Rate constants, coverage-dependent when an interaction is attached.

        batch[0] is the FULL state in this mechanism's internal order, so the
        coverages are batch[0][nobs:].  With interaction None this is exactly
        model.k and takes a static branch.
        """
        logk, = mparams
        if self.interaction is None:
            return jnp.exp(logk)
        return jnp.exp(logk + self.interaction.dlnk(batch[0][self.nobs:]))

    @partial(jit, static_argnums=(0,3,4,5,6,7,8))
    def pssh_xl(self,mparams,batch,max_iter=int(1e3),atol=1e-8,rtol=1e-8,h=1.,rcond=1e-36,second_order=False):
        xn = batch[0]
        theta = batch[-1]
        x = xn[:][self.pgl]
        xg = x[:self.nobs]
        #xl0 = x[self.nobs:]
        #xl0 = jnp.ones(self.ss.shape[1])/self.ss.shape[1]#jnp.ones(len(x)-self.nobs-1)/(len(x)-self.nobs-1)
        xl0 = self.sxli(x[self.nobs:],self.Url.shape[1])
        # ferr = lambda xle : jnp.linalg.norm(self.pssh_res(mparams,xg,inormtrig(xle[0],0.,0.),theta)\
        #                     -self.pssh_res(mparams,xg,inormtrig(xle[1],0.,0.),theta))/len(self.Vrl.flatten())
        #ferr = lambda xle : jnp.linalg.norm(self.pssh_res(mparams,xg,inormtrig(xle[0],0.,0.),theta))/len(self.Vrl.flatten())
        ferr = lambda xle, atol, rtol : jnp.logical_and(jnp.max(jnp.abs(self.pssh_res(mparams,xg,xle[0],theta)))>atol,\
                        1./(1.+jnp.max(jnp.abs(self.pssh_res(mparams,xg,xle[1],theta)))/jnp.max(jnp.abs(self.pssh_res(mparams,xg,xle[0],theta)))>rtol))
        xle = while_loop(jit(lambda xle : jnp.logical_and(ferr(xle,atol,rtol),max_iter>xle[2])),\
                   jit(lambda xle : [self.upd_xl(mparams,xg,xle[0],theta,h,rcond,second_order)[0],xle[0],xle[2]+1]),
                   [self.upd_xl(mparams,xg,xl0,theta,h,rcond,second_order)[0],xl0,0])
        return {'x':jnp.concatenate((xg,self.sxl(xle[0])))[self.pgli],
                'status':ferr(xle,atol,rtol),
                'iterations':xle[2], \
                'residuals':self.pssh_res(mparams,xg,xle[0],theta), \
                'rates':jnp.dot(self.M,self.r(mparams,[jnp.concatenate((xg,self.sxl(xle[0]))),theta]),precision=Precision.HIGHEST),\
                'xl_':xle[0]}
        # ferr = lambda xle : jnp.max(jnp.abs(self.pssh_res(mparams,xg,inormtrig(xle[0],0.,self.offset),theta)))
        # xle = while_loop(jit(lambda xle : jnp.logical_and(ferr(xle)>tol,max_iter>xle[2])),\
        #            jit(lambda xle : [self.upd_xl(mparams,xg,xle[0],theta,h,rcond,second_order)[0],xle[0],xle[2]+1]),
        #            [self.upd_xl(mparams,xg,xl0,theta,h,rcond,second_order)[0],xl0,0])
        # return jnp.concatenate((xg,xle[0]))[self.pgli], ferr(xle), xle[2], \
        #         self.pssh_res(mparams,xg,inormtrig(xle[0],0.,self.offset),theta), \
        #         jnp.dot(self.M,self.r(mparams,[jnp.concatenate((xg,xle[0])),theta]),precision=Precision.HIGHEST)

    @partial(jit, static_argnums=(0,3,4,5,6,7))
    def single_eval(self, mparams, batch,max_iter=int(1e3), tol=1e-4, h=1e-3, rcond=1e-36, second_order=False):
        xn = batch[0]
        theta = batch[-1]
        x = xn[:-1]
        xg = x[self.pgl][:self.nobs]
        xl = self.pssh_xl(mparams,batch,max_iter,tol,h,rcond,second_order)[0][self.pgl][self.nobs:]
        return jnp.dot(jnp.vstack((self.M,jnp.sum(self.M,axis=0).reshape(1,-1))),\
            self.r(mparams,[jnp.concatenate((xg,xl)),theta]),precision=Precision.HIGHEST)[self.pgli]

    def get_eq(self,mparams,x0):
        lhs = self.M.dot(mparams[0])
        m_ = (self.M).dot(self.M.T).astype(jnp.float64)
        lhs = lhs - m_[:,:self.nobs].dot(jnp.log(x0[:self.nobs]+self.prec))
        m_ = m_[self.nobs:,self.nobs:]; lhs = lhs[self.nobs:]
        logx = jnp.linalg.pinv(m_).dot(lhs)
        return jnp.exp(logx)/jnp.sum(jnp.exp(logx))


# ═══════════════════════════════════════════════════════════════════════
# Production PSSH solver — analytical Jacobian + lstsq (formerly pssh_fast.py)
# ═══════════════════════════════════════════════════════════════════════

def _analytical_dr_dx(mkm, mparams_shifted, x_full, theta):
    """Analytical dr/dx for power-law kinetics r_j = k_j * prod(x_i^a_ij).

    For standard formula: dr_j/dx_i = r_j * a_ij / x_i
    where a_ij = -M_ij for M_ij < 0 (reactant stoichiometry).

    When x_i = 0 and a_ij = 1: the derivative is k_j * prod_{m!=i}(x_m^a_mj),
    which is nonzero. We handle this by computing rates with epsilon floor.

    Returns:
        dr_dx: (n_species, n_rxn) matrix
        r: (n_rxn,) rate vector
    """
    M = mkm.M
    reactant_orders = -M * (M < 0)

    r = mkm.r(mparams_shifted, [x_full, theta])
    k = mkm.k(mparams_shifted, [x_full, theta])

    x_safe = jnp.where(x_full > 0, x_full, 1.0)
    standard = (r[None, :] * reactant_orders) / x_safe[:, None]

    eps = 1e-30
    x_eps = jnp.maximum(x_full, eps)
    f_eps = mkm.f([x_eps, theta])
    r_eps = k * f_eps
    dr_dx_eps = (r_eps[None, :] * reactant_orders) / x_eps[:, None]

    x_is_zero = (x_full < eps)[:, None]
    dr_dx = jnp.where(x_is_zero, dr_dx_eps, standard)

    # Coverage-dependent k adds a second term the power-law form above omits:
    #   dr_j/dtheta_m = r_j * (a_mj/theta_m  +  dln k_j/dtheta_m)
    # Lane P2 measured the omitted term at 2.9x-5.1x the retained one on
    # Rh(211), so dropping it points the Newton step in the wrong direction
    # rather than merely slowing it.  Static branch: None -> unchanged.
    if mkm.interaction is not None:
        dlnk = mkm.interaction.dlnk_dtheta()          # (n_col, n_surf)
        dr_dx = dr_dx.at[mkm.nobs:, :].add(
            r[None, :] * dlnk.T, indices_are_sorted=True, unique_indices=True)
    return dr_dx, r


from jax import custom_jvp as _custom_jvp


# Scale-free residual above which a chord (frozen-Jacobian) PSSH solve is not
# trusted and is redone with the full Newton core (KG MECH-51).
#
# MEASURED INSENSITIVITY (KG MECH-60): sweeping this constant over TEN decades,
# 1e-16 to 1e-6, changes nothing -- CO2 gives 0.466085 nominal and 0.999993 at
# logk0+0.1e40 at every one of them. So this is not a tuned knob. The states that
# actually need the fallback sit at a residual ABOVE 1e-6, far from any healthy
# solve (~1e-15), and the test separates them with enormous margin.
#
# The residual test is the load-bearing one. An earlier reading of the sweep
# guessed the isfinite() guard was doing the work; decomposing them shows the
# opposite -- with isfinite alone the CO2 off-nominal run returns -3111.108
# (chord failure produces FINITE but wrong iterates), while with the residual
# test alone it is correct. isfinite is kept as cheap defence, not as the
# detector.
CHORD_SAFEGUARD_RTOL = 1e-12


@_custom_jvp
def _solve_ranksafe(Amat, b):
    """LU solve with a trust-gated derivative, usable in BOTH AD modes.

    Primal: exactly jnp.linalg.solve (bit-identical to the production
    Newton step).  Tangent rule: the standard dx = A^{-1}(db - dA x), but
    evaluated against a SANITIZED matrix (A when trusted, I when not) and
    gated to zero at untrusted steps.  "Untrusted" = the primal solution
    does not actually solve its own system, which is what LU returns at
    machine-singular post-depletion PSSH states -- with platform-dependent
    garbage: denormal-tiny on Accelerate, huge-finite or NaN on OpenBLAS.
    A solution that does not solve its system has a meaningless derivative,
    so its tangent (and, via jax transposition, its cotangent) is zero,
    identically on every platform.  Healthy Newton solves sit at ~1e-14
    relative residual (the 1e-8 gate is 6 decades of headroom) and these
    solves act on the sc-normalized system where healthy updates are
    O(1)-O(1e3) (the 1e10 magnitude cap is equally generous).

    custom_jvp (not custom_vjp) so jacfwd works; reverse mode is derived by
    transposing the tangent rule, where solve(A_safe^T, .) is well-posed by
    construction -- the raw A^T triangular backward solve is what emitted
    NaN on OpenBLAS zero pivots.
    """
    return jnp.linalg.solve(Amat, b)


@_solve_ranksafe.defjvp
def _solve_ranksafe_jvp(primals, tangents):
    Amat, b = primals
    dA, db = tangents
    x = jnp.linalg.solve(Amat, b)
    resid = jnp.max(jnp.abs(Amat @ x - b))
    scale = jnp.max(jnp.abs(b)) + jnp.max(jnp.abs(Amat)) * jnp.max(jnp.abs(x)) + 1e-30
    ok = (jnp.isfinite(resid) & (resid < 1e-8 * scale)
          & jnp.all(jnp.isfinite(x))
          & (jnp.max(jnp.abs(x)) < 1e10))
    ok = lax.stop_gradient(ok)
    # Gate by where-SELECT, never by multiplication: under transposition a
    # multiplicative gate becomes 0 * cotangent, which is NaN when the
    # downstream cotangent is inf -- select gives an exact zero instead.
    x_masked = jnp.where(ok, jnp.where(jnp.isfinite(x), x, 0.0), 0.0)
    A_safe = jnp.where(ok, Amat, jnp.eye(Amat.shape[0], dtype=Amat.dtype))
    dx = jnp.where(ok,
                   jnp.linalg.solve(A_safe, db - dA @ x_masked),
                   jnp.zeros_like(x))
    return x, dx




def _pssh_newton_core(mkm, mparams, xg, xl0, theta, n_iter, h, rcond,
                      deflate_from=None, check_convergence=True,
                      use_dd_residual=False, linsolve="lstsq", dr_dx_fn=None,
                      deflate_alpha=0.0):
    """Core Newton solver for PSSH with analytical Jacobian.

    When use_dd_residual=True, computes A@r and B@r via double-double
    compensated summation (dd_matvec). This eliminates cancellation noise
    in the residual, allowing Newton to converge past the float64 floor.
    See: Lam (2017) "Reduction of round-off errors in chemical kinetics".

    dr_dx_fn: optional (mkm, mparams_shifted, x_full, theta) -> (dr_dx, r)
        rate/Jacobian producer.  Defaults to the power-law
        ``_analytical_dr_dx``.  The QB (H-tensor) backend passes a closure over
        ``pssh_qb.qb_dr_dx`` to solve the SAME A/B-projected
        reduced system via the tensor polynomial form (see pssh_qb.py).
    """
    A = mkm.A
    B = mkm.B
    if dr_dx_fn is None:
        dr_dx_fn = _analytical_dr_dx

    if use_dd_residual:
        from circx.mkm.dd_arithmetic import dd_matvec, dd_from_float

    def _newton_update(xl):
        mparams_shifted = [mparams[0] - lax.stop_gradient(jnp.max(mparams[0]))] + mparams[1:]
        x_full = jnp.concatenate((xg, mkm.sxl(xl)))

        dr_dx, r = dr_dx_fn(mkm, mparams_shifted, x_full, theta)

        if use_dd_residual:
            # Compensated sum: A@r in dd precision (eliminates cancellation noise)
            r_hi, r_lo = dd_from_float(r)
            resA_hi, resA_lo = dd_matvec(A, r_hi, r_lo)
            resB_hi, resB_lo = dd_matvec(B, r_hi, r_lo)
            resA = resA_hi + resA_lo  # collapse for lstsq (keeps dd-precise sum)
            resB = resB_hi + resB_lo
        else:
            resA = A.dot(r, precision=Precision.HIGHEST)
            resB = B.dot(r, precision=Precision.HIGHEST)

        if deflate_from is not None:
            # Farrell, Birkisson & Funke (SIAM J. Sci. Comput. 37(4):A2026, 2015):
            # M_{p,alpha}(u;r) = ||u-r||^{-p} + alpha.  The shift alpha is what makes
            # the deflated residual stay bounded away from zero far from r; with
            # alpha=0 Newton can converge to a spurious solution instead of the next
            # genuine root.  Default 0.0 preserves the shipped behaviour exactly.
            dist_sq = jnp.sum((xl - deflate_from) ** 2) + 1e-30
            if deflate_alpha:          # static Python branch: alpha=0 stays bit-identical
                defl = 1.0 / dist_sq + deflate_alpha
                resA = resA * defl
                resB = resB * defl
            else:
                resA = resA / dist_sq
                resB = resB / dist_sq

        full_jacA = A.dot(dr_dx.T, precision=Precision.HIGHEST)
        full_jacB = B.dot(dr_dx.T, precision=Precision.HIGHEST)

        dpsshA = full_jacA[:, mkm.nobs:]
        dpsshB = full_jacB[:, mkm.nobs:]
        dpsshA = _site_reduce_cols(mkm, dpsshA)
        dpsshB = _site_reduce_cols(mkm, dpsshB)

        sc = jnp.max(dpsshA + dpsshB) / 2. + 1.
        if linsolve == "solve":
            # LU solve: identical result on the (invertible, scaled) reduced
            # system, but its VJP is triangular-solve based -- unlike the
            # SVD lstsq pullback, whose 1/(sigma_i^2 - sigma_j^2) terms NaN
            # on platform-ULP-degenerate singular pairs (observed: CO2
            # backward finite on macOS, all-NaN in the linux container).
            # The IFT custom_vjp builder trusts jnp.linalg.solve on the
            # same matrices.
            # _solve_ranksafe: forward is bit-identical LU; only the VJP is
            # replaced by a rank-safe min-norm pullback.  At post-depletion
            # states the reduced Jacobian is machine-singular and OpenBLAS
            # NaNs in the backward triangular solves (Accelerate returns
            # finite garbage that downstream where-guards kill -- hence
            # macOS-finite / linux-NaN).  A uniform Tikhonov lift on the
            # forward is NOT an option: rows span ~18 decades after sc
            # normalization, so any absolute shift corrupts slow rows.
            _dxlA = _solve_ranksafe(dpsshA / sc, -resA / sc)
            _dxlB = _solve_ranksafe(dpsshB / sc, -resB / sc)
        else:
            _dxlA = jnp.linalg.lstsq(dpsshA / sc, -resA / sc, rcond=jnp.maximum(rcond, 1e-14))[0]
            _dxlB = jnp.linalg.lstsq(dpsshB / sc, -resB / sc, rcond=jnp.maximum(rcond, 1e-14))[0]
        _dxl = (_dxlA + _dxlB) / 2.
        _dxl = _site_close_incr(mkm, _dxl)

        _xl = xl + h * _dxl
        _xl_clipped = _xl * (_xl > 0) * (_xl <= 1) + 1 * (_xl > 1)
        _xl = _site_normalize(mkm, _xl_clipped)
        return _xl

    _conv_tol = 1e-12 if use_dd_residual else 1e-7

    if check_convergence:
        def newton_step(xl, _):
            x_full = jnp.concatenate((xg, mkm.sxl(xl)))
            r_unshifted = mkm.r(mparams, [x_full, theta])
            if use_dd_residual:
                _rh, _rl = dd_from_float(r_unshifted)
                _gh, _gl = dd_matvec(A, _rh, _rl)
                res = jnp.max(jnp.abs(_gh + _gl))
            else:
                res = jnp.max(jnp.abs(A.dot(r_unshifted, precision=Precision.HIGHEST)))
            xl_new = cond(res < _conv_tol, lambda x: x, _newton_update, xl)
            return xl_new, xl_new
    else:
        def newton_step(xl, _):
            xl_new = _newton_update(xl)
            return xl_new, xl_new

    xl1, _ = newton_step(xl0, None)
    xl_final, _ = scan(newton_step, xl1, jnp.arange(n_iter))

    if check_convergence:
        # The early exit above returns xl UNCHANGED once the residual clears
        # _conv_tol.  That is right for the primal and silently wrong for the
        # derivative: `lambda x: x` propagates the WARM START's tangent instead
        # of the solution's.  When the warm start already converges on entry the
        # identity branch is taken every iteration, _newton_update never runs at
        # all, and the returned value carries no functional dependence on the
        # rate constants -- measured d(theta)/d(logk) is then exactly 0 while
        # finite differences give O(0.2).  check_convergence turns itself on at
        # n_iter > 7 (line ~542), so this fires without the caller asking for it.
        #
        # Fix the derivative, not the primal.  One Newton step from a STOPPED
        # converged iterate has tangent
        #     d/dp [ x - J^-1 g(x,p) ] |_{x fixed} = -J^-1 g_p = dx*/dp,
        # i.e. exactly the implicit-function sensitivity -- which is the
        # quantity we want regardless of how the iteration reached the root, and
        # is the standard implicit-differentiation rule (Blondel et al. 2022).
        # Graft it so the primal is BIT-IDENTICAL by construction: the added
        # term is (_n - _n), an exact zero, so the returned value is still
        # xl_final to the last bit -- only its tangent changes.  Written this way
        # rather than as _n + sg(xl_final - _n), which would be bit-identical
        # only up to rounding.  In the primal the graft is also free: it folds to
        # zero and the extra update is dead code, since AD runs before lowering
        # and the tangent has already been built by then.
        _n = _newton_update(lax.stop_gradient(xl_final))
        xl_final = lax.stop_gradient(xl_final) + (_n - lax.stop_gradient(_n))
    return xl_final


def _pssh_newton_core_chord(mkm, mparams, xg, xl0, theta, n_iter, h, rcond,
                            dr_dx_fn=None, rate_fn=None):
    """Chord (frozen-Jacobian) Newton core for PSSH — the warm-start fast path.

    One FULL Newton update from xl0, then the A/B-projected Jacobians are
    assembled once at the updated point and pseudo-inverted once; every
    remaining iteration is a rate evaluation plus two matvecs (no Jacobian
    assembly, no per-iteration SVD lstsq). Converges linearly at rate
    ~||I - J0^{-1}J||, which is fast when the warm start is near the root and
    the root moves smoothly along the trajectory — the circx setting.
    Same clipping/renormalization as the full core. No deflation / dd modes
    (use the full core for those).

    dr_dx_fn: optional (mkm, mparams_shifted, x_full, theta) -> (dr_dx, r) for
        the one-time full Newton + frozen Jacobian (K-tensor backend).
    rate_fn:  optional (mkm, mparams_shifted, x_full, theta) -> r, rate-ONLY,
        used in the per-iteration chord residual (keeps the loop cheap; the
        K-tensor supplies a Jacobian-free rate closure)."""
    A = mkm.A
    B = mkm.B
    if dr_dx_fn is None:
        dr_dx_fn = _analytical_dr_dx
    if rate_fn is None:
        rate_fn = lambda _mkm, _mps, _xf, _th: _mkm.r(_mps, [_xf, _th])
    mparams_shifted = [mparams[0] - lax.stop_gradient(jnp.max(mparams[0]))] + mparams[1:]

    def _resAB(xl):
        x_full = jnp.concatenate((xg, mkm.sxl(xl)))
        r = rate_fn(mkm, mparams_shifted, x_full, theta)
        return (A.dot(r, precision=Precision.HIGHEST),
                B.dot(r, precision=Precision.HIGHEST))

    def _full_update_and_jac(xl):
        x_full = jnp.concatenate((xg, mkm.sxl(xl)))
        dr_dx, r = dr_dx_fn(mkm, mparams_shifted, x_full, theta)
        resA = A.dot(r, precision=Precision.HIGHEST)
        resB = B.dot(r, precision=Precision.HIGHEST)
        full_jacA = A.dot(dr_dx.T, precision=Precision.HIGHEST)
        full_jacB = B.dot(dr_dx.T, precision=Precision.HIGHEST)
        dpsshA = full_jacA[:, mkm.nobs:]
        dpsshB = full_jacB[:, mkm.nobs:]
        dpsshA = _site_reduce_cols(mkm, dpsshA)
        dpsshB = _site_reduce_cols(mkm, dpsshB)
        sc = jnp.max(dpsshA + dpsshB) / 2. + 1.
        rc = jnp.maximum(rcond, 1e-14)
        pinvA = jnp.linalg.pinv(dpsshA / sc, rtol=rc)
        pinvB = jnp.linalg.pinv(dpsshB / sc, rtol=rc)
        _dxlA = pinvA @ (-resA / sc)
        _dxlB = pinvB @ (-resB / sc)
        _dxl = (_dxlA + _dxlB) / 2.
        _dxl = _site_close_incr(mkm, _dxl)
        return _clip(xl + h * _dxl), pinvA, pinvB, sc

    def _clip(_xl):
        _xl_clipped = _xl * (_xl > 0) * (_xl <= 1) + 1 * (_xl > 1)
        return _site_normalize(mkm, _xl_clipped)

    # one full Newton update; J (and its pinv) frozen at the updated point
    xl1, pinvA, pinvB, sc = _full_update_and_jac(xl0)

    def chord_step(xl, _):
        resA, resB = _resAB(xl)
        _dxlA = pinvA @ (-resA / sc)
        _dxlB = pinvB @ (-resB / sc)
        _dxl = (_dxlA + _dxlB) / 2.
        _dxl = _site_close_incr(mkm, _dxl)
        xl_new = _clip(xl + h * _dxl)
        return xl_new, None

    xl_final, _ = scan(chord_step, xl1, jnp.arange(n_iter))
    return xl_final


def pssh_xl_fast(mkm, mparams, batch, n_iter=7, h=1., rcond=1e-36,
                 deflate=False, rate_floor=1e-20, check_convergence=None,
                 use_dd_residual=False, chord=False, linsolve="lstsq",
                 dr_dx_fn=None, rate_fn=None):
    """Production PSSH solve — analytical Jacobian, lstsq, convergence check.

    9.6x faster than AD-based pssh_xl. Same Newton iteration, same SVD projection.

    When use_dd_residual=True, computes A@r via double-double compensated
    summation. Eliminates cancellation noise in the residual, allowing
    convergence past the float64 accumulation floor (~10^-8 for MKM).

    When chord=True, uses the frozen-Jacobian (chord) core: one full Newton
    update, then the pseudo-inverted Jacobian is reused for all remaining
    iterations (rate eval + matvec each) — the warm-start fast path used by
    the circx integration loop. Incompatible with deflate/use_dd_residual.
    FORWARD-ONLY: the chord core does not trace under jax.grad/jacfwd
    (pinv inside the remat/cond scan body); use chord=False for gradients —
    the full-Newton path differentiates in both modes (~3 s for a full CO2
    outlet gradient).
    """
    if check_convergence is None:
        # DO NOT auto-enable the early exit (KG MECH-62).
        #
        # This used to read `n_iter > 7 or use_dd_residual`, so any caller asking
        # for more than 7 iterations silently got different DERIVATIVE semantics.
        # The exit returns the iterate unchanged once converged, which is right
        # for the primal and wrong for the tangent: `lambda x: x` propagates the
        # WARM START's tangent. Production runs n_iter=8, one past the threshold.
        #
        # MECH-44 patched that by grafting an implicit-function tangent back on.
        # It fixed ethylene and made CO2 far worse: the graft's tangent is
        # -J^{-1} g_p from a SINGLE Newton step, and where J is near-singular
        # (CO2 past the depoisoning front) that single-step solve amplifies
        # without limit, while the tangent of the FULL 8-step iteration is
        # self-damping. Measured at the CO2 operating point, max|grad|:
        #     early exit + graft   9.988e+10   (true value ~38.6)
        #     no early exit        4.191e+01
        # and jacfwd-vs-jax.grad consistency 0.5582 -> 0.9984. Ethylene is
        # unaffected (cmp6 +4.13686e-02 -> +4.13986e-02, reference +4.13516e-02).
        #
        # Cost is confined to the gradient path, because the chord core does not
        # use this branch at all: ethylene chord=True 58.4 -> 57.5 ms, chord=False
        # 48.1 -> 83.5 ms; CO2 chord=True 81.1 -> 83.3 ms, chord=False 133.0 ->
        # 159.2 ms. Forward values are unchanged to 4-5 digits.
        #
        # The exit remains available as an explicit opt-in for callers that want
        # the speed and do not differentiate; the graft below still protects them.
        check_convergence = use_dd_residual

    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    if chord and not (deflate or use_dd_residual):
        xl_chord = _pssh_newton_core_chord(mkm, mparams, xg, xl0, theta,
                                           n_iter, h, rcond,
                                           dr_dx_fn=dr_dx_fn, rate_fn=rate_fn)
        # SAFEGUARD THE FROZEN JACOBIAN (KG MECH-51).
        #
        # The chord core converges linearly at ~||I - J0^{-1} J||, which is small
        # only while the warm start stays near the root -- its own docstring says
        # so, and nothing enforced it. Off the nominal parameters that premise
        # fails: on CO2 at logk0 + 0.1 in one component the chord solve reaches a
        # scale-free residual of 1.2e-10 where the full core reaches 1.2e-15, and
        # it drives a coverage to EXACTLY 0.0 (the full core holds it at 1.5e-17).
        # A zero coverage means log(0) in the rate law and r*a/theta = 0/0 in the
        # Jacobian, and the integration then diverges: conversion -3111 with the
        # gas flow up ~1700x.
        #
        # So verify rather than assume. The test is SCALE-FREE (max|A r| / max|r|)
        # because an absolute residual scores a collapsed state as excellent --
        # the trap this project has hit repeatedly. The threshold is loose on
        # purpose: a healthy solve here sits at ~1e-15, so 1e-12 leaves three
        # decades of headroom and still separates it from the 1.2e-10 failure by
        # two. It is a detector for "the frozen Jacobian stopped being valid",
        # not a convergence criterion.
        #
        # When it fires we pay one full Newton solve; when it does not, the
        # returned value is xl_chord unchanged, so the nominal path stays
        # bit-identical and keeps the chord speedup.
        def _rel_resid(xl):
            xf = jnp.concatenate((xg, mkm.sxl(xl)))
            r = mkm.r(mparams, [xf, theta])
            return (jnp.max(jnp.abs(mkm.A.dot(r, precision=Precision.HIGHEST)))
                    / jnp.maximum(jnp.max(jnp.abs(r)), 1e-300))

        _chord_ok = jnp.all(jnp.isfinite(xl_chord)) & (
            _rel_resid(xl_chord) < CHORD_SAFEGUARD_RTOL)
        xl_final = lax.cond(
            _chord_ok,
            lambda _: xl_chord,
            lambda _: _pssh_newton_core(mkm, mparams, xg, xl0, theta,
                                        n_iter, h, rcond, deflate_from=None,
                                        check_convergence=check_convergence,
                                        use_dd_residual=False,
                                        linsolve=linsolve, dr_dx_fn=dr_dx_fn),
            operand=None)
    else:
        xl_final = _pssh_newton_core(mkm, mparams, xg, xl0, theta,
                                     n_iter, h, rcond, deflate_from=None,
                                     check_convergence=check_convergence,
                                     use_dd_residual=use_dd_residual,
                                     linsolve=linsolve, dr_dx_fn=dr_dx_fn)

    if deflate:
        x_full_check = jnp.concatenate((xg, mkm.sxl(xl_final)))
        r_check = mkm.r(mparams, [x_full_check, theta])
        max_rate = jnp.max(jnp.abs(r_check))
        is_trivial = max_rate < rate_floor

        xl_deflated = _pssh_newton_core(mkm, mparams, xg, xl0, theta,
                                         n_iter, h, rcond,
                                         deflate_from=xl_final,
                                         check_convergence=check_convergence,
                                         use_dd_residual=use_dd_residual)
        xl_final = jnp.where(is_trivial, xl_deflated, xl_final)

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    return {
        'x': x_full[mkm.pgli],
        'rates': jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'xl_': xl_final,
    }


def pssh_xl_fast_fwd(mkm, mparams, batch, n_iter=7, h=1., rcond=1e-36,
                     linsolve="lstsq"):
    """Forward-only PSSH solve via fori_loop (not differentiable)."""
    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    A = mkm.A
    B = mkm.B

    def newton_body(i, xl):
        _xl0 = xl
        mparams_shifted = [mparams[0] - lax.stop_gradient(jnp.max(mparams[0]))] + mparams[1:]
        x_full = jnp.concatenate((xg, mkm.sxl(_xl0)))

        dr_dx, r = _analytical_dr_dx(mkm, mparams_shifted, x_full, theta)

        resA = A.dot(r, precision=Precision.HIGHEST)
        resB = B.dot(r, precision=Precision.HIGHEST)

        full_jacA = A.dot(dr_dx.T, precision=Precision.HIGHEST)
        full_jacB = B.dot(dr_dx.T, precision=Precision.HIGHEST)

        dpsshA = full_jacA[:, mkm.nobs:]
        dpsshB = full_jacB[:, mkm.nobs:]
        dpsshA = _site_reduce_cols(mkm, dpsshA)
        dpsshB = _site_reduce_cols(mkm, dpsshB)

        sc = jnp.max(dpsshA + dpsshB) / 2. + 1.
        if linsolve == "solve":
            # LU solve: identical result on the (invertible, scaled) reduced
            # system, but its VJP is triangular-solve based -- unlike the
            # SVD lstsq pullback, whose 1/(sigma_i^2 - sigma_j^2) terms NaN
            # on platform-ULP-degenerate singular pairs (observed: CO2
            # backward finite on macOS, all-NaN in the linux container).
            # The IFT custom_vjp builder trusts jnp.linalg.solve on the
            # same matrices.
            # _solve_ranksafe: forward is bit-identical LU; only the VJP is
            # replaced by a rank-safe min-norm pullback.  At post-depletion
            # states the reduced Jacobian is machine-singular and OpenBLAS
            # NaNs in the backward triangular solves (Accelerate returns
            # finite garbage that downstream where-guards kill -- hence
            # macOS-finite / linux-NaN).  A uniform Tikhonov lift on the
            # forward is NOT an option: rows span ~18 decades after sc
            # normalization, so any absolute shift corrupts slow rows.
            _dxlA = _solve_ranksafe(dpsshA / sc, -resA / sc)
            _dxlB = _solve_ranksafe(dpsshB / sc, -resB / sc)
        else:
            _dxlA = jnp.linalg.lstsq(dpsshA / sc, -resA / sc, rcond=jnp.maximum(rcond, 1e-14))[0]
            _dxlB = jnp.linalg.lstsq(dpsshB / sc, -resB / sc, rcond=jnp.maximum(rcond, 1e-14))[0]
        _dxl = (_dxlA + _dxlB) / 2.
        _dxl = _site_close_incr(mkm, _dxl)
        _xl = _xl0 + h * _dxl
        _xl_clipped = _xl * (_xl > 0) * (_xl <= 1) + 1 * (_xl > 1)
        _xl = _site_normalize(mkm, _xl_clipped)
        return _xl

    xl1 = newton_body(0, xl0)
    xl_final = fori_loop(0, n_iter, newton_body, xl1)

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    return {
        'x': x_full[mkm.pgli],
        'rates': jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'xl_': xl_final,
    }


def pssh_xl_implicit(mkm, mparams, batch, n_iter=7):
    """PSSH solve with implicit differentiation backward pass."""
    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    _solve = _make_implicit_pssh(mkm, theta, n_iter)
    xl_final = _solve(mparams[0], xg, xl0)

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    return {
        'x': x_full[mkm.pgli],
        'rates': jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'xl_': xl_final,
    }


def _make_implicit_pssh_theta_arg(mkm, n_iter):
    """IFT custom_vjp PSSH solve with theta (temperature) as an EXPLICIT
    argument -- usable inside traced contexts (e.g. the circx scan body),
    where the original closure-over-theta builder cannot be constructed.
    theta receives a zero cotangent (temperature is not differentiated)."""
    A = mkm.A
    nobs = mkm.nobs

    @custom_vjp
    def solve(logk, xg, xl0, theta):
        def newton_body(i, xl):
            logk_sh = logk - lax.stop_gradient(jnp.max(logk))
            x_full = jnp.concatenate((xg, mkm.sxl(xl)))
            dr_dx, r = _analytical_dr_dx(mkm, [logk_sh], x_full, theta)
            resA = A.dot(r, precision=Precision.HIGHEST)
            jacA = A.dot(dr_dx.T, precision=Precision.HIGHEST)
            dA = _site_reduce_cols(mkm, jacA[:, nobs:])
            sc = jnp.max(jnp.abs(dA)) + 1.
            dxl = jnp.linalg.solve(dA / sc, -resA / sc)
            dxl = _site_close_incr(mkm, dxl)
            xl_new = xl + dxl
            xl_new = (xl_new * (xl_new > 0) * (xl_new <= 1) + 1 * (xl_new > 1))
            return _site_normalize(mkm, xl_new)
        xl1 = newton_body(0, xl0)
        return fori_loop(0, n_iter, newton_body, xl1)

    def solve_fwd(logk, xg, xl0, theta):
        xl_final = solve(logk, xg, xl0, theta)
        return xl_final, (xl_final, logk, xg, theta)

    def solve_bwd(res, g_xl):
        xl_final, logk, xg, theta = res
        logk_sh = logk - jnp.max(logk)
        x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
        dr_dx, r_sh = _analytical_dr_dx(mkm, [logk_sh], x_full, theta)
        full_jac = A.dot(dr_dx.T, precision=Precision.HIGHEST)
        J_ll_red = _site_reduce_cols(mkm, full_jac[:, nobs:])
        J_lg = full_jac[:, :nobs]
        df_dlogk = A * r_sh[None, :]
        g_red = _site_reduce_cols(mkm, g_xl[None, :])[0]
        sc = jnp.max(jnp.abs(J_ll_red)) + 1.0
        # RANK-SAFE adjoint solve: at post-depletion states the reduced PSSH
        # Jacobian is genuinely rank-deficient (dead rows for vanished
        # species) and a plain LU solve returns inf/NaN -- the actual root
        # cause of the platform-split gradient NaNs (macOS survived on
        # denormals through the unrolled path). lstsq (min-norm) is safe
        # HERE because a custom_vjp backward is never differentiated again,
        # so lstsq's own fragile VJP never runs.
        lam = jnp.linalg.lstsq(J_ll_red.T / sc, g_red / sc,
                               rcond=1e-12)[0]
        return (-lam @ df_dlogk, -lam @ J_lg,
                jnp.zeros_like(xl_final), jnp.zeros_like(theta))

    solve.defvjp(solve_fwd, solve_bwd)
    return solve


def _make_implicit_pssh(mkm, theta, n_iter):
    """Build custom_vjp-wrapped PSSH solve. Non-diff args in closure."""
    A = mkm.A
    B = mkm.B
    nobs = mkm.nobs

    @custom_vjp
    def solve(logk, xg, xl0):
        def newton_body(i, xl):
            logk_sh = logk - lax.stop_gradient(jnp.max(logk))
            x_full = jnp.concatenate((xg, mkm.sxl(xl)))
            dr_dx, r = _analytical_dr_dx(mkm, [logk_sh], x_full, theta)
            resA = A.dot(r, precision=Precision.HIGHEST)
            resB = B.dot(r, precision=Precision.HIGHEST)
            jacA = A.dot(dr_dx.T, precision=Precision.HIGHEST)
            jacB = B.dot(dr_dx.T, precision=Precision.HIGHEST)
            dA = _site_reduce_cols(mkm, jacA[:, nobs:])
            dB = _site_reduce_cols(mkm, jacB[:, nobs:])
            sc = jnp.max(dA + dB) / 2. + 1.
            dxl = (jnp.linalg.solve(dA / sc, -resA / sc) +
                   jnp.linalg.solve(dB / sc, -resB / sc)) / 2.
            dxl = _site_close_incr(mkm, dxl)
            xl_new = xl + dxl
            xl_new = (xl_new * (xl_new > 0) * (xl_new <= 1) + 1 * (xl_new > 1))
            return _site_normalize(mkm, xl_new)

        xl1 = newton_body(0, xl0)
        return fori_loop(0, n_iter, newton_body, xl1)

    def solve_fwd(logk, xg, xl0):
        xl_final = solve(logk, xg, xl0)
        return xl_final, (xl_final, logk, xg)

    def solve_bwd(res, g_xl):
        xl_final, logk, xg = res
        logk_sh = logk - jnp.max(logk)
        x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
        dr_dx, r_sh = _analytical_dr_dx(mkm, [logk_sh], x_full, theta)

        full_jac = A.dot(dr_dx.T, precision=Precision.HIGHEST)
        J_ll_red = _site_reduce_cols(mkm, full_jac[:, nobs:])
        J_lg = full_jac[:, :nobs]
        df_dlogk = A * r_sh[None, :]

        g_red = _site_reduce_cols(mkm, g_xl[None, :])[0]
        sc = jnp.max(jnp.abs(J_ll_red)) + 1.0
        lam = jnp.linalg.solve(J_ll_red.T / sc, g_red / sc)

        return (-lam @ df_dlogk, -lam @ J_lg, jnp.zeros_like(xl_final))

    solve.defvjp(solve_fwd, solve_bwd)
    return solve


# ═══════════════════════════════════════════════════════════════════════
# Scan-based PSSH solver (formerly pssh_scan.py)
# ═══════════════════════════════════════════════════════════════════════

def pssh_xl_scan(mkm, mparams, batch, n_iter=15, h=1., rcond=1e-36, second_order=False):
    """Scan-based PSSH solve with fixed Newton iteration count (AD Jacobian)."""
    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    xl1 = mkm.upd_xl(mparams, xg, xl0, theta, h, rcond, second_order)[0]

    def newton_step(xl, _):
        xl_new = mkm.upd_xl(mparams, xg, xl, theta, h, rcond, second_order)[0]
        return xl_new, xl_new

    xl_final, _ = scan(newton_step, xl1, jnp.arange(n_iter))

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    return {
        'x': x_full[mkm.pgli],
        'rates': jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'xl_': xl_final,
    }
