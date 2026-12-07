"""Gas-only integration controls for batch and continuous stirred-tank reactors.

Case: reversible first-order A <-> B, unit total concentration, fixed volume.
Operator: current finite_rate_integrate plus batch/CSTR example balances.
Control: closed-form scalar backward-Euler history and its hand-differentiated
parameter Jacobian. Continuous analytic trajectories check time refinement.
Falsifier: any full-history, conservation, derivative or first-order gate fails.
These controls establish only this linear gas-phase example, not every MKM.
"""
import importlib.util
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('gas_phase_example',
    Path(__file__).resolve().parents[1] / 'examples/gas_phase_reactors.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

pytestmark = pytest.mark.verification
OPTIONS = dict(newton_iters=4, root_atol=2e-13, root_rtol=2e-13)


def params(q):
    return {'k': q[:2], 'dilution': q[2], 'inlet': jnp.array([.4, .6])}


def oracle(times, q, initial=.8, batch=False):
    kf, kr, d = map(float, q)
    if batch:
        d = 0.
    lam = kf + kr + d
    a = kr + d*.4
    equilibrium = a / lam
    eq_grad = np.array([-a, lam-a, .4*lam-a]) / lam**2
    if batch:
        eq_grad[2] = 0.
    lam_grad = np.array([1., 1., 0. if batch else 1.])
    decay = np.r_[1., np.cumprod(1. / (1.+lam*np.diff(times)))]
    log_grad = np.r_[0., -np.cumsum(np.diff(times)/(1.+lam*np.diff(times)))]
    gas_a = equilibrium + (initial-equilibrium)*decay
    derivative = ((1.-decay[:, None])*eq_grad
                  + (initial-equilibrium)*decay[:, None]*log_grad[:, None]*lam_grad)
    return np.stack((gas_a, 1.-gas_a), axis=-1), np.stack((derivative,-derivative),axis=1)


@pytest.mark.parametrize('kind', ['batch', 'cstr'])
def test_complete_history_and_parameter_derivatives(kind, record_property):
    times=jnp.array([0., .03, .11, .28, .61, 1.])
    q=jnp.array([.7,.2,.4])
    initial=jnp.array([.8,.2])
    run=jax.jit(lambda p: example.simulate(kind,times,initial,params(p),**OPTIONS))
    result=run(q)
    expected,jacobian=oracle(np.asarray(times),np.asarray(q),batch=kind=='batch')
    assert bool(result.success)
    assert np.asarray(result.step_success).all()
    np.testing.assert_allclose(result.states,expected,rtol=3e-11,atol=2e-13)
    record_property('full_history_max_abs',float(np.max(np.abs(np.asarray(result.states)-expected))))
    np.testing.assert_allclose(np.asarray(result.states).sum(axis=-1),1.,atol=2e-12)
    assert np.asarray(result.states).min() >= 0.
    history=lambda p: run(p).states
    for name,derivative in [('forward',jax.jacfwd(history)),('reverse',jax.jacrev(history))]:
        actual=jax.jit(derivative)(q)
        np.testing.assert_allclose(actual,jacobian,rtol=3e-9,atol=3e-11)
        record_property(name+'_jacobian_max_abs',float(np.max(np.abs(np.asarray(actual)-jacobian))))


def test_zero_flow_cstr_reduces_to_batch():
    times=jnp.linspace(0.,1.,11)
    p=params(jnp.array([.7,.2,0.]))
    initial=jnp.array([.8,.2])
    batch=example.simulate('batch',times,initial,p,**OPTIONS)
    cstr=example.simulate('cstr',times,initial,p,**OPTIONS)
    assert bool(batch.success) and bool(cstr.success)
    np.testing.assert_allclose(batch.states,cstr.states,atol=2e-13,rtol=2e-12)


@pytest.mark.parametrize('kind', ['batch','cstr'])
def test_refinement_against_continuous_trajectory(kind, record_property):
    q=jnp.array([.7,.2,.4])
    d=0. if kind=='batch' else .4
    lam=.7+.2+d
    equilibrium=(.2+d*.4)/lam
    errors=[]
    for count in (21,41,81):
        times=jnp.linspace(0.,2.,count)
        result=example.simulate(kind,times,jnp.array([.8,.2]),params(q),**OPTIONS)
        assert bool(result.success)
        exact=equilibrium+(.8-equilibrium)*np.exp(-lam*np.asarray(times))
        errors.append(float(np.max(np.abs(np.asarray(result.states)[:,0]-exact))))
    assert errors[0]/errors[1]>1.8 and errors[1]/errors[2]>1.8, errors
    record_property('continuous_full_history_errors_21_41_81',str(errors))


def test_no_reaction_and_no_flow_preserves_every_state():
    times=jnp.array([0.,.1,.6,1.])
    initial=jnp.array([.8,.2])
    result=example.simulate('cstr',times,initial,params(jnp.zeros(3)),**OPTIONS)
    assert bool(result.success)
    np.testing.assert_array_equal(result.states,np.tile(np.asarray(initial),(4,1)))
