#!/usr/bin/env bash
set -euo pipefail
proof_dir=$(cd "$(dirname "$0")" && pwd)
cd "${1:?supply a mathlib4 checkout at v4.19.0}"
test "$(git rev-parse HEAD)" = c44e0c8ee63ca166450922a373c7409c5d26b00b
case "$(lake env lean --version)" in
  "Lean (version 4.19.0,"*"commit 6caaee842e94,"*) ;;
  *) echo "Expected Lean 4.19.0 at 6caaee842e94" >&2; exit 1 ;;
esac
lake exe cache get Mathlib/Algebra/Module/LinearMap/Basic.lean \
  Mathlib/Analysis/Calculus/Deriv/MeanValue.lean Mathlib/Analysis/Calculus/Deriv/Pow.lean \
  Mathlib/Analysis/Normed/Group/Basic.lean Mathlib/Tactic/Linarith.lean Mathlib/Tactic/Ring.lean
lake env lean -DwarningAsError=true "$proof_dir/ExtentReduction.lean"
lake env lean -DwarningAsError=true "$proof_dir/InverseBounds.lean"
lake env lean -DwarningAsError=true "$proof_dir/Discovery.lean"
lake env lean -DwarningAsError=true "$proof_dir/Precision.lean"
