# Core model + PSSH solvers
from .model import model
from .pssh import pssh
from .rates import power_law, arrhenius, lhhw
from .pssh_fast import pssh_xl_fast
from .pssh_auto import pssh_xl_auto
from .pssh_adjoint import pssh_xl_adjoint

# Quadratic-bilinear (Carleman) H-tensor infrastructure
from .htensor import (
    build_E_tensor, build_E_tensor_o3,
    build_H_tensor, build_H_tensor_o3, partition_H, partition_H_o3,   # canonical (H)
    build_K_tensor, build_K_tensor_o3, partition_K, partition_K_o3,   # backward-compat (K)
    build_pssh_blocks_o3,
)
from .qcspax import qcspax_solve_o3, kcsp_warmstart, qcspax_tof

# DD precision polish (-xp suffix)
from .dd_polish import dd_pssh_polish

# Mechanism + analysis
from .mechanism import Mechanism
from .analysis import rate_jacobian, stiffness_profile
