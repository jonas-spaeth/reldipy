from typing import Iterable, Optional, Tuple
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import rankdata


def create_sample_dataset(
    n_timesteps: int,
    m_ensemble_members: int,
    true_variance: Iterable[float],
    model_variance: Optional[Iterable[float]] = None,
    keep_members: bool = False,
    mean: float | Tuple["str", float] = 0.0,
    random_seed: int = 42,
    distribution: str = "normal",
) -> xr.Dataset:
    """
    Create a sample dataset for testing the reliability diagram.

    Args:
        n_timesteps (int): Number of timesteps.
        m_ensemble_members (int): Number of ensemble members.
        true_variance (list): List of true variances.
        model_variance (list): List of model variances, same shape as true_variance. If None, then model_variance = true_variance.
        keep_members (bool): Whether to keep individual ensemble members in the dataset. Defaults to False.
        random_seed (int): Random seed for reproducibility. Defaults to 42.
    Returns:
        xarray.Dataset: A dataset containing the spread, squared error, and true variance.
    """
    np.random.seed(random_seed)
    n = n_timesteps
    m = m_ensemble_members
    # time = pd.timedelta_range(0, periods=n, freq="D")
    time = np.arange(n)

    all_samples = []
    all_squared_errors = []
    all_spread = []
    all_truths = []
    all_unbiased_squared_errors = []

    if keep_members:
        all_individual_forecasts = []

    if isinstance(mean, tuple):
        assert mean[0] == "normal", "Only 'normal' mean shifts are implemented."
        mean_shift_std = mean[1]
        means = np.random.normal(loc=0.0, scale=mean_shift_std, size=n)
        print(f"Using normally distributed mean shifts with std={mean_shift_std}.")
    elif isinstance(mean, (int, float)):
        means = np.ones(n) * mean
        print(f"Using constant mean of {mean}.")
    else:
        raise ValueError("mean must be a float or a tuple ('normal', std).")

    true_variance = np.asarray(true_variance)
    if true_variance.ndim == 0:
        true_variance = np.full(n, float(true_variance))
    else:
        assert (
            true_variance.size == n
        ), f"true_variance must have length {n} or be a scalar."

    if model_variance is None:
        model_variance = true_variance.copy()
    else:
        model_variance = np.asarray(model_variance)
        if model_variance.ndim == 0:
            model_variance = np.full(n, float(model_variance))
        else:
            assert (
                model_variance.size == n
            ), f"model_variance must have length {n} or be a scalar."

    for var_true, var_model, mean in zip(true_variance, model_variance, means):
        match distribution:
            case "normal":
                ensemble = np.random.normal(loc=mean, scale=var_model**0.5, size=m)
                truth = np.random.normal(loc=mean, scale=var_true**0.5, size=1)
            case "uniform":
                # mean = 0.0
                var = var_model
                half_width = np.sqrt(3 * var)
                a, b = mean - half_width, mean + half_width
                ensemble = np.random.uniform(a, b, size=m)

                # mean = 0.0
                var = var_true
                half_width = np.sqrt(3 * var)
                a, b = mean - half_width, mean + half_width
                truth = np.random.uniform(a, b, size=1)
            case _:
                raise ValueError(f"Unknown distribution: {distribution}")

        ens_mean = ensemble.mean()

        ens_var = ensemble.var(ddof=1)
        all_truths.append(truth)
        all_samples.append(ensemble)
        squared_error = np.square(ens_mean - truth)
        all_squared_errors.append(squared_error)
        unbiased_squared_error = (m / (m + 1)) * squared_error
        all_unbiased_squared_errors.append(unbiased_squared_error)
        all_spread.append(ens_var)

        if keep_members:
            all_individual_forecasts.append(ensemble)

    all_samples = np.array(all_samples).flatten()
    all_squared_errors = np.array(all_squared_errors).flatten()
    all_spread = np.array(all_spread).flatten()
    all_truths = np.array(all_truths).flatten()
    all_unbiased_squared_errors = np.array(all_unbiased_squared_errors).flatten()

    if keep_members:
        all_individual_forecasts = np.array(all_individual_forecasts)

    ds = xr.Dataset(
        data_vars=dict(
            spread=("time", all_spread),
            squared_error=("time", all_squared_errors),
            unbiased_squared_error=("time", all_unbiased_squared_errors),
            true_variance=("time", true_variance),
            true_mean=("time", means),  
            model_variance=("time", model_variance),
            obs=("time", all_truths),
        ),
        coords=dict(time=time),
    )

    if keep_members:
        member_coord = np.arange(m)
        ds["forecast"] = xr.DataArray(
            all_individual_forecasts,
            dims=["time", "member"],
            coords=dict(member=member_coord, time=time),
        )

    return ds


def variance_equally_distributed(ntimesteps, categories):
    """Helper function to create a list of variances that are equally distributed across categories."""
    n_categories = len(categories)
    assert (
        ntimesteps % n_categories
    ) == 0, f"number of timesteps ({ntimesteps}) not divisible by number of categories ({n_categories})"
    n_timesteps_per_category = ntimesteps // n_categories
    return np.concatenate(
        [np.full(n_timesteps_per_category, value) for value in categories]
    )


def quantile_transform(
    data: xr.DataArray,
    *,
    dim: str,
    method: str = "average",
) -> xr.DataArray:
    """
    Replace each value with its empirical quantile along a given dimension.

    :param data: Input data.
    :type data: xr.DataArray
    :param dim: Dimension along which quantiles are computed.
    :type dim: str
    :param method: Ranking method passed to :func:`scipy.stats.rankdata`.
    :type method: str

    :returns: Data with values in ``[0, 1]`` giving quantile positions along ``dim``.
    :rtype: xr.DataArray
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

    :param dataset: Dataset to be binned.
    :type dataset: xr.Dataset
    :param value_var: Name of the variable whose quantile-transformed values define bins.
    :type value_var: str
    :param n_bins: Number of quantile bins.
    :type n_bins: int
    :param along_dim: Dimension along which quantiles (and binning) are computed.
    :type along_dim: str

    :returns: Grouped object or dataset reduced by the mean over ``along_dim`` within each bin.
    :rtype: xr.core.groupby.DatasetGroupBy
    """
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


def spread_error_stats(
    forecast: xr.DataArray | xr.Dataset,
    analysis: xr.DataArray | xr.Dataset,
    ens_dim="number",
    spread_unbiased: bool = True,
    error_unbiased: bool = True,
) -> xr.Dataset:
    """
    Compute ensemble variance and squared error between ensemble mean and analysis.

    Args:
        forecast (xr.DataArray or xr.Dataset): Forecast ensemble with an ensemble dimension.
        analysis (xr.DataArray or xr.Dataset): Analysis data without an ensemble dimension.
        ens_dim (str): Name of the ensemble dimension in the forecast data. Defaults to "number".
        spread_unbiased (bool): Whether to apply Bessel's correction to the ensemble variance. Defaults to True.
        error_unbiased (bool): Whether to apply a correction factor to the squared error. Defaults to True.

    Returns:
        xr.Dataset: A dataset containing the ensemble variance, squared error, and ensemble size.
    """
    ens_mean = forecast.mean(dim=ens_dim)
    ens_var = forecast.var(dim=ens_dim, ddof=1 if spread_unbiased else 0)
    ens_size = forecast[ens_dim].size
    if ens_dim in analysis.dims and analysis[ens_dim].size == 1:
        analysis = analysis.squeeze(dim=ens_dim, drop=True)
    squared_error = (ens_mean - analysis) ** 2
    if error_unbiased:
        squared_error *= ens_size / (ens_size + 1)

    ds = xr.Dataset(
        data_vars=dict(
            ens_variance=ens_var, squared_error=squared_error, ens_size=ens_size
        )
    )
    return ds
