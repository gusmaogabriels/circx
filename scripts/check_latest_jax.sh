#!/usr/bin/env bash
# Test one installed wheel against the newest stable JAX for this interpreter.
set -euo pipefail
if [[ $# != 2 || ! -f $1 || $1 != *.whl ]]; then
    echo "Usage: bash scripts/check_latest_jax.sh WHEEL NEW_RESULTS_DIR" >&2
    exit 2
fi
wheel=$1
out=$2
mkdir -p "$(dirname "$out")"
mkdir "$out"
env_dir=$(mktemp -d)
trap 'rm -rf -- "$env_dir"' EXIT
unset PYTHONPATH
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m venv "$env_dir"
py=$env_dir/bin/python
pip_cmd=("$py" -m pip --isolated --disable-pip-version-check)
"${pip_cmd[@]}" install -q --only-binary=:all: 'pip>=25.1'

# Resolve JAX independently so a constraint cannot silently select an older release.
latest=$("${pip_cmd[@]}" index versions jax --only-binary=:all: --json |
    "$py" -c 'import json, sys; print(json.load(sys.stdin)["latest"])')
echo "Testing JAX $latest on $("$py" --version)"
"${pip_cmd[@]}" install --only-binary=:all: "jax==$latest" "${wheel}[test]"
"${pip_cmd[@]}" check
"${pip_cmd[@]}" freeze --all > "$out/installed.txt"
"$py" scripts/check_artifact.py
"$py" - "$latest" <<'PY'
from importlib.metadata import version
import sys
import jax

print(f"JAX {jax.__version__}, jaxlib {version('jaxlib')}, devices {jax.devices()}")
if jax.__version__ != sys.argv[1] or not jax.config.x64_enabled:
    raise SystemExit("Unexpected JAX version or precision")
PY
"$py" -m benchmarks.release.full_suite --output "$out"
