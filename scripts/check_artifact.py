"""Inspect the installed wheel without executing numerical calculations."""
import ast
from pathlib import Path
import importlib.metadata
import json
import sys
import circx

root = Path(__file__).resolve().parents[1]
installed = Path(circx.__file__).resolve()
assert not installed.is_relative_to(root/'src'), 'Test the installed wheel, not the source tree'
assert circx.__version__ == importlib.metadata.version('circx')
# JAX can install SciPy transitively. Guard our own numerical paths,
# including lazy imports, without making assumptions about JAX internals.
for source in installed.parent.rglob("*.py"):
    for node in ast.walk(ast.parse(source.read_bytes())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        assert all(name.split(".")[0] != "scipy" for name in modules), (source, node.lineno)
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
