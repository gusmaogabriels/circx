"""Host checks for a particular experiment, independent of the spatial solver."""

from dataclasses import dataclass, fields
import math
from numbers import Integral, Real


# These five maxima are accumulated before AND after the nonlinear fit.
# A later evaluation cannot decrease an earlier maximum.
COMMON_CHECKS = ("noise", "readings", "validation", "extent", "sensitivity")
Pair = tuple[float, float] | None


def _representable(x):
    if isinstance(x, bool) or not isinstance(x, Real) or x < 0:
        return False
    try:
        ratio = (int(x), 1) if isinstance(x, Integral) else x.as_integer_ratio()
        return math.isfinite(x) and float(x).as_integer_ratio() == ratio
    except (OverflowError, ValueError, AttributeError):
        return False


@dataclass(frozen=True, kw_only=True)
class AxialEvidence:
    """Additional necessary conditions for one proposed joint reduction.

    Each pair gives a nonnegative error and its inclusive upper bound in
    matching units. For a strict physical predicate use (0, 0) on success
    and (1, 0) on violation. Use None for missing evidence, including unknown
    budgets. Submit maxima over all required operating conditions and cells.
    """

    residual: Pair = None
    domain: Pair = None
    attraction: Pair = None
    inventory: Pair = None
    storage: Pair = None
    spatial: Pair = None
    temporal: Pair = None
    derivative: Pair = None
    stationarity: Pair = None
    common: Pair = None
    refit: Pair = None
    rank: Pair = None
    precision: Pair = None
    prediction: Pair = None

    def __post_init__(self):
        for field in fields(self):
            pair = getattr(self, field.name)
            if pair is None:
                continue
            if (
                type(pair) is not tuple
                or len(pair) != 2
                or any(not _representable(x) for x in pair)
            ):
                raise ValueError(f"{field.name} requires a finite nonnegative binary64 pair")
            object.__setattr__(self, field.name, tuple(map(float, pair)))

    @property
    def missing(self):
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is None)

    @property
    def violations(self):
        return tuple(
            f.name
            for f in fields(self)
            if (pair := getattr(self, f.name)) is not None and pair[0] > pair[1]
        )

    @property
    def decision(self):
        if self.violations:
            return "reject"
        return "unresolved" if self.missing else "pass"
