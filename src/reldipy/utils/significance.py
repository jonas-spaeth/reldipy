import numpy as np
import xarray as xr
import xskillscore

DataArrayOrDataset = xr.DataArray | xr.Dataset


def ci_from_bootstrap(data, alpha=0.05, iteration_dim="iteration"):
    """Calculate confidence intervals from bootstrap iterations.
    
    Args:
        data (DataArrayOrDataset): Input data with an 'iteration' dimension.
        alpha (float): Significance level for confidence intervals (default: 0.05).
        iteration_dim (str): Name of the iteration dimension (default: 'iteration').

    Returns:
        Tuple[DataArrayOrDataset, DataArrayOrDataset, DataArrayOrDataset]:
            - raw: The original data (first iteration).
            - lower: The lower bound of the confidence interval.
            - upper: The upper bound of the confidence interval.
    """
    raw = data.isel({iteration_dim: 0})
    lower = data.isel({iteration_dim: slice(1, None)}).quantile(dim=iteration_dim, q=alpha / 2)
    upper = data.isel({iteration_dim: slice(1, None)}).quantile(dim=iteration_dim, q=1 - alpha / 2)
    # errors = np.abs(np.asarray([raw - lower, upper - raw]))
    return raw, lower, upper  # errors


def resample_iterations(
    data: DataArrayOrDataset, resample_iterations_idx=False, **kwargs
):
    """
    Resample data along 'iteration' dimension using provided indices.

    Wraps xskillscore.resample_iterations_idx, but includes the original data as the first iteration.

    Parameters
    ----------
    data : xr.DataArray or xr.Dataset
        Input data with an 'iteration' dimension.
    resample_iterations_idx : bool, optional
        If True, use ``xskillscore.resample_iterations_idx``.
        If False, use ``xskillscore.resample_iterations``. Default is False.
    **kwargs
        Additional keyword arguments passed to the xskillscore resampling function.

    Returns
    -------
    xr.DataArray or xr.Dataset
        Resampled data.
    """
    raw: DataArrayOrDataset = data.assign_coords(iteration=0).expand_dims(
        dim="iteration"
    )

    if resample_iterations_idx:
        iterated: DataArrayOrDataset = xskillscore.resample_iterations_idx(
            data, **kwargs
        )
    else:
        iterated: DataArrayOrDataset = xskillscore.resample_iterations(data, **kwargs)

    return xr.concat(
        [
            raw,
            iterated.assign_coords(
                iteration=np.arange(1, iterated.sizes["iteration"] + 1)
            ),
        ],
        dim="iteration",
    )


def ci_includes(h0, lower, upper):
    """
    Check if the confidence interval includes the null hypothesis value.

    Args:
        h0 (float): Null hypothesis value.
        lower (xr.DataArray): Lower bound of the confidence interval.
        upper (xr.DataArray): Upper bound of the confidence interval.
    Returns:
        xr.DataArray: Boolean array indicating if the CI includes h0.
    """

    return (lower <= h0) & (upper >= h0)
