"""Independent reaction stoichiometry, gas transport matrix and two adaptive integrators."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from chemistry import initial_state

# Species rows CO, O2, CO2, CO*, O2*, O*, CO2*, vacancy. Columns are net forward steps.
M = np.array([[-1,0,0,0,0],[0,-1,0,0,0],[0,0,0,0,1],[1,0,0,-1,0],
              [0,1,-1,0,0],[0,0,2,-1,0],[0,0,0,1,-1],[-1,-1,-1,1,1]])
COUNTS = np.array([[1,0,1,1,0,0,1,0],[1,2,2,1,2,1,2,0],[0,0,0,1,1,1,1,1]])


def reaction(x, k):
    co, o2, co2, a, b, d, e = x.T
    site = 1-x[:,3:].sum(axis=1)
    forward = np.array([co*site,o2*site,b*site,a*d,e]).T * k[::2]
    reverse = np.array([a,b,d*d,e*site,co2*site]).T * k[1::2]
    return (forward-reverse) @ M[:7].T


class Bed:
    def __init__(self, case):
        n = case['cells']
        dz = case['length']/n
        v = case['superficial_velocity']/case['porosity']
        d = case['dispersion']
        self.capacity = case['site_capacity']/case['porosity']
        self.a = np.zeros((n,n))
        self.feed = v/dz
        for i in range(n-1):
            outflow = v/dz+d/dz**2
            backflow = d/dz**2
            self.a[i:i+2,i] += [-outflow,outflow]
            self.a[i:i+2,i+1] += [backflow,-backflow]
        self.a[-1,-1] -= v/dz
        self.initial = initial_state(case).ravel()
        self.n = n

    def rhs(self, t, state, k):
        x = state.reshape(self.n,7)
        dx = reaction(x,k)
        dx[:,:3] = self.capacity*dx[:,:3] + self.a@x[:,:3]
        co = 0.55*np.sin(np.pi*(t-0.75)/1.5)**2 if 0.75 < t < 2.25 else 0.
        dx[0,:3] += self.feed*np.array([co,0.18,0])
        return dx.ravel()

    def jac(self, t, x, k):
        # Analytic continuation of the polynomial RHS, one column per concentration.
        return np.column_stack([self.rhs(t, x+1e-25j*col,k).imag/1e-25 for col in np.eye(x.size)])

    def be(self, t, k):
        x = self.initial.copy()
        history = [x]
        for left,right in zip(t,t[1:]):
            dt = right-left
            fun = lambda y: y-x-dt*self.rhs(right,y,k)
            sol = root(fun, x, jac=lambda y: np.eye(x.size)-dt*self.jac(right,y,k),tol=2e-11)
            if np.max(np.abs(fun(sol.x)))>2e-11:
                raise ArithmeticError('Independent BE root residual')
            x = sol.x
            history.append(x)
        return np.asarray(history).reshape(len(t),self.n,7)


def design(case, nt):
    return np.array([[i,case['cells']-1,s] for i in range(nt//16,nt+1,nt//16) for s in range(3)])


def prepare(case, output):
    np.testing.assert_array_equal(COUNTS@M,0)
    from chemistry import node_rhs, feed_values
    bed = Bed(case)
    n = case['cells']
    k = np.array(case['rates'])
    rng = np.random.default_rng(72)
    x = rng.uniform(.01,.12,(n,7))
    # Guard the independent sign, boundary and field-order conventions.
    rhs = [node_rhs(x[max(0,i-1)],x[i],x[min(n-1,i+1)],feed_values(1.52),k,case,
                    i==0,i==n-1) for i in range(n)]
    np.testing.assert_allclose(bed.rhs(1.52,x.ravel(),k), np.ravel(rhs),rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(bed.rhs(0,bed.initial,k),0,rtol=0,atol=1e-12)
    times = np.linspace(0,case['end_time'],1537)
    def adaptive(method, rtol, atol):
        sol = solve_ivp(lambda t,y:bed.rhs(t,y,k),(0.,times[-1]),bed.initial,
                        method=method,t_eval=times,rtol=rtol,atol=atol,max_step=.04)
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y.T.reshape(len(times),n,7)
    history = adaptive('Radau',2e-10,2e-13)
    bdf = adaptive('BDF',1e-10,1e-13)
    agreement = float(np.max(abs(bdf-history)))
    if agreement > 1e-7:
        raise ArithmeticError(f'Reference integration discrepancy {agreement}')
    np.savez_compressed(output/'reference.npz',times=times,history=history)
    data = dict(Radau_BDF_max_abs=agreement, spectra=[])
    for tcheck in (0.,1.5,2.25,3.0):
        it = int(np.argmin(abs(times-tcheck)))
        state = history[it]
        for label,scale in [('benchmark',1.),('unaccelerated_CO_pair',.01)]:
            trial = k.copy()
            trial[:2] *= scale
            # Fixed gases, first cell, evaluate the kinetic timescales only.
            y = state[0].astype(complex)
            fixed_gas_jac = np.column_stack([
                reaction((y+1e-25j*col)[None,:],trial)[0,3:].imag/1e-25
                for col in np.eye(7)[3:]])
            modes = np.linalg.eigvals(fixed_gas_jac)
            modes = sorted(modes,key=lambda q:q.real)
            if max(q.real for q in modes) >= 0:
                raise ArithmeticError(f'Unexpected growing surface mode {modes}')
            data['spectra'].append(dict(time=times[it],case=label,
                decay_rates=[float(-q.real) for q in modes],
                imaginary_parts=[float(q.imag) for q in modes],
                ratio=float(modes[0].real/modes[-1].real)))
    (output/'reference.json').write_text(json.dumps(data,indent=2)+'\n')


def curvature_check(case, output):
    """Independent observed curvature along three log-rate directions of different kinds."""
    k = np.array(case['rates'])
    bed = Bed(case)
    nt=case['curvature_steps']
    t=np.linspace(0,case['end_time'],nt+1)
    idx=tuple(design(case,nt).T)
    with np.load(output/'reference.npz') as ref:
        targets=ref['history'][::1536//nt][idx]
    def cost(step):
        error=(bed.be(t,k*np.exp(step))[idx]-targets)/case['sigma']
        return .5*np.dot(error,error)
    zero=np.zeros(10)
    base=cost(zero)
    vals=[]
    for direction in (np.eye(10)[0],np.eye(10)[6],np.arange(1,11)/np.sqrt(385)):
        def derivative(h):
            return (cost(h*direction)+cost(-h*direction)-2*base)/h**2
        a,b=derivative(.001),derivative(.0005)
        est=(4*b-a)/3
        vals.append(dict(direction=direction.tolist(),observed_directional_hessian=est,
                         refinement_abs=abs(b-a)))
    for name in ('circx','discopt'):
        with np.load(output/f'{name}-{nt}.npz') as bundle:
            np.testing.assert_allclose(bundle['loss'],base,rtol=2e-7,atol=1e-10)
            for row in vals:
                v=np.array(row['direction'])
                val=float(v@bundle['hessian']@v)
                np.testing.assert_allclose(val,row['observed_directional_hessian'],rtol=8e-5,atol=2e-5)
                row[name]=val
    (output/'independent-curvature.json').write_text(json.dumps(vals,indent=2)+'\n')
