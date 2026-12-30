"""Input, artifact and process-boundary contracts."""
import copy
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from packaging.requirements import Requirement
from circx.specs import input_schema, validate_spec

SPEC = {'model': 'damped_oscillator', 'parameters': {'omega': 1.3, 'gamma': .2},
        'initial': [1., -.2], 'grid': [0., .1, .3, .7]}


def invoke(*args):
    return subprocess.run([sys.executable, '-m', 'circx', *map(str,args)],
                          text=True, capture_output=True, timeout=90)


def test_discovery_and_validation_do_not_import_jax():
    code = "import circx,sys; circx.capabilities(); circx.input_schema(); circx.validate_spec({}); assert 'jax' not in sys.modules"
    process = subprocess.run([sys.executable, '-c', code], capture_output=True,text=True,timeout=20)
    assert process.returncode == 0, process.stderr
    report = invoke('capabilities')
    assert report.returncode == 0
    assert json.loads(report.stdout)['package'] == 'circx'


def test_installed_console_and_module_agree():
    executable = shutil.which('circx', path=sysconfig.get_path('scripts'))
    assert executable, 'The wheel must install the circx executable'
    commands = {'capabilities', 'schema', 'validate', 'simulate', 'skill', 'feedback'}
    console = subprocess.run([executable, 'capabilities'], check=True, capture_output=True,
                             text=True, timeout=20)
    report = json.loads(console.stdout)
    assert report == json.loads(invoke('capabilities').stdout)
    assert set(report['commands']) == commands
    assert report['version'] == metadata.version('circx')
    major = int(report['version'].split('.')[0])
    assert report['release_status'] == ('pre-1.0' if major == 0 else '1.0 or later')
    assert 'mcp' not in report
    distribution = metadata.metadata('circx')
    assert 'Repository, https://github.com/gusmaogabriels/circx' in distribution.get_all('Project-URL', [])
    assert 'mcp' not in distribution.get_all('Provides-Extra', [])
    requirements = {Requirement(item).name.lower() for item in distribution.get_all('Requires-Dist', [])}
    assert requirements.isdisjoint({'mcp', 'fastmcp'})
    help_text = invoke('--help').stdout
    assert all(command in help_text for command in commands)


def test_schema_and_semantic_validation():
    schema = input_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(SPEC)
    assert validate_spec(SPEC)['valid']
    invalid = [dict(SPEC, typo=1), dict(SPEC, grid=[0., 0.]),
               dict(SPEC, schema_version='2'), dict(SPEC, model='arbitrary_pde'),
               dict(SPEC, initial=[1.]), dict(SPEC, precision='complex128')]
    for value in invalid:
        report = validate_spec(value)
        assert not report['valid'] and report['errors']
    for omega in [False, '1.3', float('nan'), float('inf'), -1.]:
        value = copy.deepcopy(SPEC)
        value['parameters']['omega'] = omega
        assert not validate_spec(value)['valid']
    value = dict(SPEC, model='gas_batch', parameters={'k': [.7,.2]})
    assert not validate_spec(value)['valid']  # negative gas initial condition


def test_cli_artifact_success_failure_and_no_overwrite(tmp_path):
    source = tmp_path/'input.json'
    source.write_text(json.dumps(SPEC))
    output = tmp_path/'result'
    process = invoke('simulate', source, '--output', output)
    assert process.returncode == 0, process.stderr + process.stdout
    report = json.loads(process.stdout)
    assert report['success'] and report['state_shape'] == [4,2]
    with np.load(output/'trajectory.npz', allow_pickle=False) as arrays:
        assert arrays['states'].shape == (4,2)
        assert bool(arrays['success'])
    saved = (output/'summary.json').read_bytes()
    assert invoke('simulate',source,'--output',output).returncode == 2
    assert (output/'summary.json').read_bytes() == saved
    failed = dict(SPEC, solver={'newton_iters':0})
    source.write_text(json.dumps(failed))
    process = invoke('simulate',source,'--output',tmp_path/'failed')
    assert process.returncode == 3, process.stdout
    report = json.loads(process.stdout)
    assert report['status'] == 'numerical_failure' and report['first_failed_sample'] == 1


def test_cli_invalid_json_and_feedback(tmp_path):
    path = tmp_path/'invalid.json'
    path.write_text('{')
    assert invoke('validate',path).returncode == 2
    path.write_text(json.dumps(dict(SPEC, typo=1)))
    output = tmp_path/'must-not-exist'
    assert invoke('simulate',path,'--output',output).returncode == 2
    assert not output.exists()
    report = json.loads(invoke('feedback').stdout)
    assert report['sent'] is False and report['minimal_reproducer'] == ''
