"""Inspect the installed wheel without executing numerical calculations."""
from pathlib import Path
import importlib.metadata
import json
import sys
import circx

root = Path(__file__).resolve().parents[1]
installed = Path(circx.__file__).resolve()
assert not installed.is_relative_to(root/'src'), 'Test the installed wheel, not the source tree'
assert circx.__version__ == importlib.metadata.version('circx')
tables = installed.parent / 'data' / 'shomate'
assert {p.name for p in tables.glob('*.json')} == {'gusmao_cu111_surface.json'}
surface = json.loads((tables / 'gusmao_cu111_surface.json').read_text())
assert len(surface) == 20 and all(name.endswith('*_Cu_111') for name in surface)
assert (installed.parent/'skills/circx-diagnostics/SKILL.md').is_file()
assert not list(installed.parent.rglob('_archive'))
assert not list(installed.parent.rglob('_experimental'))
circx.capabilities()
circx.input_schema()
assert 'jax' not in sys.modules, 'Discovery must stay independent of numerical initialization'
print(json.dumps({'installed':str(installed),'version':circx.__version__,
                  'archives':0,'data_present':True,'cu111_surface_fits':len(surface),
                  'discovery_imports_jax':False}))
