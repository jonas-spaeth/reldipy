from reldipy.core import (
    bin_by_quantiles,
    create_sample_dataset,
    variance_equally_distributed,
    spread_error_stats,
)

from . import plotting
from . import utils
from . import estimators
from . import experimental
from . import pbased

__version__ = "0.1.0"

__all__ = [
    "create_sample_dataset",
    "variance_equally_distributed",
    "bin_by_quantiles",
    "plotting",
    "utils",
    "spread_error_stats",
    "estimators",
    "experimental",
    "pbased",
]
