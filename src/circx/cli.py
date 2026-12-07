"""CLI for discovery, input validation and explicit local execution."""
import argparse
import hashlib
import json
from pathlib import Path
from importlib.resources import files
import sys
import time

from ._version import __version__
from .discovery import capabilities
from .feedback import feedback_template
from .specs import input_schema, validate_spec


def _print(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def _read(path):
    with Path(path).open('rb') as stream:
        data = stream.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("input JSON exceeds 1 MB")
    return json.loads(data)


def run_simulation(spec, output):
    """Execute a validated registered model and save an immutable result folder."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    import jax
    import numpy as np
    from ._api import simulate
    from .models import prepare_spec

    jax.config.update('jax_enable_x64', spec['precision'] == 'float64')
    problem, parameters, grid, method = prepare_spec(spec)
    result = jax.jit(lambda p: simulate(problem, p, grid=grid, method=method))(parameters)
    jax.block_until_ready(result.states)
    wall = time.perf_counter() - start
    failed = np.flatnonzero(~np.asarray(result.step_success))
    success = bool(result.success)
    first_failure = None if success else (int(failed[0])+1 if failed.size else 0)
    if not np.isfinite(np.asarray(result.states[0])).all():
        first_failure = 0
    payload = json.dumps(spec, sort_keys=True, allow_nan=False)
    summary = {
        'schema_version': '1', 'package_version': __version__,
        'success': success, 'status': 'success' if success else 'numerical_failure',
        'first_failed_sample': first_failure, 'model': spec['model'],
        'method': 'BackwardEuler', 'precision': spec['precision'],
        'state_shape': list(result.states.shape),
        'wall_seconds_including_import_compile_and_solve': wall,
        'jax_version': jax.__version__, 'backend': jax.default_backend(),
        'input_sha256': hashlib.sha256(payload.encode()).hexdigest(),
        'artifacts': {'input': str(output/'input.json'), 'arrays': str(output/'trajectory.npz')},
        'accuracy_note': 'Success is an algebraic acceptance gate. Assess temporal error by grid refinement.',
    }
    (output/'input.json').write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(output/'trajectory.npz', **{
        name: np.asarray(getattr(result, name)) for name in result._fields})
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='circx', description='Validate model inputs and run simulations with circx.')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('capabilities', help='list supported solvers, models and tools')
    sub.add_parser('schema', help='print the registered-model JSON schema')
    sub.add_parser('feedback', help='print a blank feedback report')
    sub.add_parser('skill', help='show the numerical diagnostics guide')
    validate = sub.add_parser('validate', help='check a registered model input')
    validate.add_argument('input', help='path to the model JSON file')
    run = sub.add_parser('simulate', help='run a model and save its trajectory')
    run.add_argument('input', help='path to the model JSON file')
    run.add_argument('--output', required=True, help='new output directory, never overwritten')
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities': _print(capabilities())
        elif args.command == 'schema': _print(input_schema())
        elif args.command == 'skill':
            skill = files('circx').joinpath('skills/circx-diagnostics/SKILL.md')
            print(skill.read_text(encoding='utf-8'), end='')
        elif args.command == 'feedback': _print(feedback_template())
        else:
            validation = validate_spec(_read(args.input))
            if args.command == 'validate' or not validation['valid']:
                _print(validation)
                return 0 if validation['valid'] else 2
            summary = run_simulation(validation['normalized'], args.output)
            _print(summary)
            return 0 if summary['success'] else 3
    except (ValueError, OSError, ImportError) as error:
        _print({'success': False, 'error': {'code': type(error).__name__, 'message': str(error)}})
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
