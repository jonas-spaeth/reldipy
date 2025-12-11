from reldipy.core import (
    bin_by_quantiles,
    create_sample_dataset,
    variance_equally_distributed,
    spread_error_stats,
)

from . import utils
from . import estimators
from . import experimental

# Optional modules with heavier dependencies; import lazily if available.
try:
    from . import plotting
except ImportError:
    plotting = None

try:
    from . import pbased
except ImportError:
    pbased = None

__version__ = "0.1.0"

__all__ = [
    "create_sample_dataset",
    "variance_equally_distributed",
    "bin_by_quantiles",
    "utils",
    "spread_error_stats",
    "estimators",
    "experimental",
]

if plotting is not None:
    __all__.append("plotting")
if pbased is not None:
    __all__.append("pbased")
