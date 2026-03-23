import numpy as np
import xarray as xr
from scipy.stats import rankdata


def quantile_transform(
    data: xr.DataArray,
    *,
    dim: str,
    method: str = "average",
) -> xr.DataArray:
    """
    Replace each value with its empirical quantile along a given dimension.

    The empirical quantile is computed by ranking the data along ``dim`` and
    scaling the ranks to the interval ``[0, 1]``.

    Parameters
    ----------
    data : xr.DataArray
        Input data.
    dim : str
        Dimension along which empirical quantiles are computed.
    method : str
        Ranking method passed to :func:`scipy.stats.rankdata`.

    Returns
    -------
    xr.DataArray
        DataArray with values in the interval ``[0, 1]`` giving the empirical
        quantile position along ``dim``.
    """

    def _to_quantiles(arr: np.ndarray) -> np.ndarray:
        ranks = rankdata(arr, method=method, axis=-1)  # ranks from 1..N
        return (ranks - 1) / (arr.shape[-1] - 1)  # normalize to [0,1]

    return xr.apply_ufunc(
        _to_quantiles,
        data,
        input_core_dims=[[dim]],
        output_core_dims=[[dim]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs=dict(allow_rechunk=True),
        output_dtypes=[float],
    )


def bin_by_quantiles(
    dataset: xr.Dataset,
    *,
    value_var: str,
    n_bins: int,
    along_dim: str,
):
    """
    Bin a dataset by the empirical quantiles of one variable along a dimension.

    The values of ``value_var`` are transformed to empirical quantiles along
    ``along_dim`` and used to define ``n_bins`` equally populated bins. The
    dataset is then grouped by these bins and reduced by taking the mean
    over ``along_dim`` within each bin.

    Parameters
    ----------
    dataset : xr.Dataset
        Dataset to be binned.
    value_var : str
        Name of the variable whose empirical quantiles define the bins.
    n_bins : int
        Number of quantile bins.
    along_dim : str
        Dimension along which quantiles and binning are computed.

    Returns
    -------
    xr.core.groupby.DatasetGroupBy
        Dataset grouped by quantile bins, or the dataset reduced by the mean
        over ``along_dim`` within each bin.
    """
    # dataset = _unwrap_dataset(dataset)
    if value_var not in dataset:
        raise KeyError(f"Variable '{value_var}' not found in dataset.")
    if along_dim not in dataset.dims:
        raise ValueError(
            f"Dimension '{along_dim}' not found in dataset.dims {tuple(dataset.dims)}"
        )
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    if not all(isinstance(dataset[v].data, np.ndarray) for v in dataset.data_vars):
        print(
            "Warning: "
            "Loading data into memory because required for grouping if `flox` is not installed."
        )
        dataset.load()

    q_values = quantile_transform(dataset[value_var], dim=along_dim)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    grouped = dataset.groupby_bins(
        q_values,
        bins=bin_edges,
        include_lowest=True,
        labels=None,
    )

    return grouped
