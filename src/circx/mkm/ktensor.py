"""Backward-compatible alias — the K-tensor module is now htensor.py.

Historically "K-tensor"; the object is the quadratic-bilinear (Carleman)
H-tensor. Import from ``circx.mkm.htensor`` in new code.
"""
from .htensor import *  # noqa: F401,F403
