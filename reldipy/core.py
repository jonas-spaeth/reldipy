from typing import Iterable, Optional, Tuple, Callable
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import rankdata, norm, skewnorm

# Default styles for time-varying variance/mean generators
_DEFAULT_VARIANCE_STYLES = {
    "x-large": lambda rng, n: rng.chisquare(df=3, size=n) / 3,
    "large": lambda rng, n: rng.chisquare(df=7, size=n) / 7,
    "medium": lambda rng, n: rng.chisquare(df=30, size=n) / 30,
    "small": lambda rng, n: rng.chisquare(df=150, size=n) / 150,
}
# _DEFAULT_VARIANCE_STYLES = {
#     "large": lambda rng, n: rng.chisquare(df=3, size=n) / 3,
#     "medium": lambda rng, n: rng.chisquare(df=6, size=n) / 6,
#     "small": lambda rng, n: rng.chisquare(df=12, size=n) / 12,
#     "x-small": lambda rng, n: rng.chisquare(df=18, size=n) / 18,
#     "xx-small": lambda rng, n: rng.chisquare(df=35, size=n) / 35,
# }

_DEFAULT_MEAN_STYLES = {
    "large": lambda rng, n: rng.normal(loc=0.0, scale=0.5, size=n),
    "medium": lambda rng, n: rng.normal(loc=0.0, scale=0.15, size=n),
    "small": lambda rng, n: rng.normal(loc=0.0, scale=0.05, size=n),
}
# _DEFAULT_MEAN_STYLES = {
#     "large": lambda rng, n: rng.normal(loc=0.0, scale=1.0, size=n),
#     "medium": lambda rng, n: rng.normal(loc=0.0, scale=0.5, size=n),
#     "small": lambda rng, n: rng.normal(loc=0.0, scale=0.25, size=n),
#     "x-small": lambda rng, n: rng.normal(loc=0.0, scale=0.18, size=n),
#     "xx-small": lambda rng, n: rng.normal(loc=0.0, scale=0.05, size=n),
# }


def sample_variance_series(
    n_timesteps: int,
    *,
    style: str = "medium",
    distribution: str = "chisquare",
    df: Optional[float] = None,
    random_seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a variance time series of length ``n_timesteps``.

    Defaults use chi-squared draws scaled by df for small/medium/large variability.
    """
    rng = rng or np.random.default_rng(random_seed)
    if distribution == "chisquare":
        if df is None:
            df_map = {
                "x-large": 3,
                "large": 7,
                "medium": 30,
                "small": 150,
            }
            if style not in df_map:
                raise ValueError(f"Unknown style '{style}' for variance.")
            df = df_map[style]
        return rng.chisquare(df=df, size=n_timesteps) / df
    elif distribution == "normal":
        # interpret df as variance if provided; otherwise style sets variance
        var_map = {"large": 0.5, "medium": 0.15, "small": 0.05}
        variance = df if df is not None else var_map.get(style, None)
        if variance is None:
            raise ValueError(f"Unknown style '{style}' for variance.")
        return rng.normal(loc=0.0, scale=np.sqrt(variance), size=n_timesteps) ** 2
    else:
        raise ValueError(f"Unsupported variance distribution '{distribution}'.")


def sample_mean_series(
    n_timesteps: int,
    *,
    style: str = "medium",
    distribution: str = "normal",
    loc: float = 0.0,
    scale: Optional[float] = None,
    random_seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a mean time series of length ``n_timesteps``.

    Defaults are normal draws with small/medium/large variability (std dev).
    """
    rng = rng or np.random.default_rng(random_seed)
    if distribution == "normal":
        scale_map = {
            "large": 0.5,
            "medium": 0.15,
            "small": 0.05,
        }
        sd = scale if scale is not None else scale_map.get(style, None)
        if sd is None:
            raise ValueError(f"Unknown style '{style}' for mean.")
        return rng.normal(loc=loc, scale=sd, size=n_timesteps)
    else:
        raise ValueError(f"Unsupported mean distribution '{distribution}'.")


class SyntheticForecasts:
    """Simulates toy ensemble/observation datasets and exposes them as xarray."""

    DEFAULT_VARIABLE_ORDER = [
        "forecast",
        "obs",
        "ens_mean",
        "true_mean",
        "ens_variance",
        "true_variance",
        "ens_p_interval",
        "true_p_interval",
        "obs_interval_indicator",
    ]

    def __init__(
        self,
        n_timesteps: int,
        m_ensemble_members: int,
        true_variance: Iterable[float],
        model_variance: Optional[Iterable[float]] = None,
        true_mean: float | Tuple["str", float] = 0.0,
        model_mean: Optional[float | Tuple["str", float]] = None,
        distribution: str = "normal",
        probability_intervals: Optional[
            Iterable[tuple[Optional[float], Optional[float]]]
        ] = None,
    ) -> None:
        self.n_timesteps = n_timesteps
        self.m_ensemble_members = m_ensemble_members
        self.true_variance_spec = true_variance
        self.model_variance_spec = model_variance
        self.true_mean_spec = true_mean
        self.model_mean_spec = model_mean
        self.distribution = distribution
        self.probability_intervals = (
            None
            if probability_intervals is None
            else [
                (
                    None if lo is None else float(lo),
                    None if hi is None else float(hi),
                )
                for lo, hi in probability_intervals
            ]
        )
        # Preserve original constructor arguments for reprs/backward compat
        self.true_variance = true_variance
        self.model_variance = model_variance
        self.true_mean = true_mean
        self.model_mean = model_mean
        self._dataset: xr.Dataset | None = None

        if self.distribution == "skewnormal":
            self.skew_a = 10

    @property
    def dataset(self) -> xr.Dataset:
        if self._dataset is None:
            raise ValueError("Dataset not generated yet; call to_dataset() first.")
        return self._dataset

    def _make_rng(self, seed: int) -> np.random.Generator:
        return np.random.default_rng(seed)

    def _series(self, spec, name: str, rng: np.random.Generator) -> np.ndarray:
        if isinstance(spec, str):
            renderer = _DEFAULT_VARIANCE_STYLES.get(spec) or _DEFAULT_MEAN_STYLES.get(
                spec
            )
            if renderer is None:
                raise ValueError(f"Unknown spec '{spec}' for {name}.")
            return renderer(rng, self.n_timesteps)
        if callable(spec):
            return spec(rng, self.n_timesteps)
        arr = np.asarray(spec)
        if arr.ndim == 0:
            return np.full(self.n_timesteps, float(arr))
        if arr.size != self.n_timesteps:
            raise ValueError(f"{name} must have length {self.n_timesteps}.")
        return arr

    def _mean_series(self, spec, rng: np.random.Generator, label: str) -> np.ndarray:
        if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
            kind, arg = spec
            if kind != "normal":
                raise ValueError("Only normal mean shifts supported (kind='normal').")
            return rng.normal(loc=0.0, scale=arg, size=self.n_timesteps)
        if isinstance(spec, (int, float)):
            return np.full(self.n_timesteps, float(spec))
        return self._series(spec, label, rng)

    def _draw(
        self, rng: np.random.Generator, mean: float, variance: float, size: int
    ) -> np.ndarray:
        if self.distribution == "normal":
            return rng.normal(loc=mean, scale=np.sqrt(variance), size=size)
        if self.distribution == "uniform":
            half_width = np.sqrt(3 * variance)
            a, b = mean - half_width, mean + half_width
            return rng.uniform(a, b, size=size)
        if self.distribution == "skewnormal":
            a = float(self.skew_a)  # store on self
            loc, scale = skewnorm_loc_scale_from_mean_var(mean, variance, a)
            return skewnorm.rvs(a, loc=loc, scale=scale, size=size, random_state=rng)
        raise ValueError(f"Unsupported distribution '{self.distribution}'.")

    def _interval_bounds(self):
        """
        Return interval bounds and population probabilities for fixed thresholds.
        """
        if self.probability_intervals is None:
            return None
        if len(self.probability_intervals) == 0:
            return None

        lows = np.array(
            [
                (-np.inf if lo is None else float(lo))
                for lo, _ in self.probability_intervals
            ]
        )
        highs = np.array(
            [
                (np.inf if hi is None else float(hi))
                for _, hi in self.probability_intervals
            ]
        )

        if np.any(highs <= lows):
            raise ValueError(
                "Interval bounds must satisfy low < high for all intervals."
            )

        interval_index = pd.IntervalIndex.from_tuples(
            list(zip(lows, highs)), closed="right"
        )
        return interval_index, lows, highs

    def _simulate(self, rng: np.random.Generator, keep_members: bool):
        true_var = self._series(self.true_variance_spec, "true_variance", rng)
        model_var = (
            self._series(self.model_variance_spec, "model_variance", rng)
            if self.model_variance_spec is not None
            else true_var
        )

        true_mean = self._mean_series(self.true_mean_spec, rng, "true_mean")
        model_mean = (
            self._mean_series(self.model_mean_spec, rng, "model_mean")
            if self.model_mean_spec is not None
            else true_mean
        )

        ens_means = []
        ens_vars = []
        truths = []
        members = [] if keep_members else None

        for m_mean, t_mean, m_var, t_var in zip(
            model_mean, true_mean, model_var, true_var
        ):
            samples = self._draw(rng, m_mean, m_var, self.m_ensemble_members)
            truth = self._draw(rng, t_mean, t_var, 1)
            ens_means.append(samples.mean())
            ens_vars.append(samples.var(ddof=1))
            truths.append(truth.squeeze())
            if keep_members and members is not None:
                members.append(samples)

        data = dict(
            ens_mean=np.array(ens_means),
            ens_variance=np.array(ens_vars),
            true_variance=true_var,
            true_mean=true_mean,
            obs=np.array(truths),
        )
        if self.model_variance_spec is not None:
            data["model_variance"] = model_var
        if self.model_mean_spec is not None:
            data["model_mean"] = model_mean
        members_arr = (
            np.array(members) if keep_members and members is not None else None
        )
        return data, members_arr

    def to_dataset(
        self, *, keep_members: bool = True, random_seed: int = 42
    ) -> xr.Dataset:
        rng = self._make_rng(random_seed)
        data, members = self._simulate(rng, keep_members=keep_members)
        ds = xr.Dataset(
            {
                k: ("time", v)
                for k, v in data.items()
                if k not in {"model_variance", "model_mean"}
            },
            coords=dict(time=np.arange(self.n_timesteps)),
        )
        if "model_variance" in data:
            ds["model_variance"] = ("time", data["model_variance"])
        if "model_mean" in data:
            ds["model_mean"] = ("time", data["model_mean"])

        interval_data = self._interval_bounds()
        if interval_data is not None:
            interval_index, lows, highs = interval_data
            ds = ds.assign_coords(interval=("interval", interval_index))
            # ds["interval_low"] = ("interval", lows)
            # ds["interval_high"] = ("interval", highs)

            # Population probability using the known distribution
            if self.distribution == "normal":
                sd = np.sqrt(data["true_variance"])
                cdf_high = norm.cdf(highs[:, None], loc=data["true_mean"], scale=sd)
                cdf_low = norm.cdf(lows[:, None], loc=data["true_mean"], scale=sd)
                pop_probs = cdf_high - cdf_low
            elif self.distribution == "uniform":
                half_width = np.sqrt(3 * data["true_variance"])
                a = data["true_mean"] - half_width
                b = data["true_mean"] + half_width

                def _uniform_cdf(x):
                    return np.clip((x - a) / (b - a), 0.0, 1.0)

                pop_probs = _uniform_cdf(highs[:, None]) - _uniform_cdf(lows[:, None])
            elif self.distribution == "skewnormal":
                loc, scale = skewnorm_loc_scale_from_mean_var(
                    data["true_mean"], data["true_variance"], a=self.skew_a
                )
                cdf_high = skewnorm.cdf(
                    highs[:, None],
                    a=self.skew_a,
                    loc=loc[None, :],
                    scale=scale[None, :],
                )
                cdf_low = skewnorm.cdf(
                    lows[:, None], a=self.skew_a, loc=loc[None, :], scale=scale[None, :]
                )
                pop_probs = cdf_high - cdf_low
            else:
                raise ValueError(
                    f"Unsupported distribution '{self.distribution}' for interval probabilities."
                )

            ds["true_p_interval"] = (("interval", "time"), pop_probs)

            obs_vals = data["obs"]  # numpy array (time,)
            obs_in = (obs_vals[None, :] > lows[:, None]) & (
                obs_vals[None, :] <= highs[:, None]
            )
            ds["obs_interval_indicator"] = (("interval", "time"), obs_in.astype(float))

            if keep_members and members is not None:
                members_arr = np.asarray(members)  # shape (time, member)
                interval_mask = (members_arr[None, :, :] > lows[:, None, None]) & (
                    members_arr[None, :, :] <= highs[:, None, None]
                )
                ds["ens_p_interval"] = (
                    ("interval", "time"),
                    interval_mask.mean(axis=2),
                )

        if keep_members and members is not None:
            ds["forecast"] = (
                ("time", "member"),
                members,
            )

        # final sorting of variables
        var_order = [v for v in self.DEFAULT_VARIABLE_ORDER if v in ds.data_vars]
        other_vars = [v for v in ds.data_vars if v not in var_order]
        ds = ds[[*var_order, *other_vars]]

        self._dataset = ds
        return ds

    def spread_error(
        self,
        analysis: Optional[xr.DataArray] = None,
        ens_dim: str = "member",
        spread_unbiased: bool = True,
        error_unbiased: bool = True,
    ) -> xr.Dataset:
        """
        Convenience wrapper around spread_error_stats using the generated dataset.
        """
        ds = self.dataset
        if "forecast" not in ds:
            raise ValueError(
                "Forecast members not kept; regenerate with keep_members=True."
            )
        analysis_da = analysis if analysis is not None else ds.get("obs")
        if analysis_da is None:
            raise ValueError(
                "Analysis data required; provide `analysis` or ensure 'obs' exists."
            )
        return spread_error_stats(
            ds["forecast"],
            analysis_da,
            ens_dim=ens_dim,
            spread_unbiased=spread_unbiased,
            error_unbiased=error_unbiased,
        )

    # Friendly representations for notebooks and logs
    def _repr_html_(self) -> str:
        def summarize(arr):
            arr_np = np.asarray(arr)
            if arr_np.ndim == 0 or np.all(arr_np == arr_np.flat[0]):
                return arr_np.item() if arr_np.ndim == 0 else arr_np.flat[0]
            return f"var={float(arr_np.var()):.3f}"

        rows = [
            ("timesteps", self.n_timesteps),
            ("ensemble members", self.m_ensemble_members),
            ("distribution", self.distribution),
            ("true_mean", summarize(self.true_mean)),
            (
                "model_mean",
                (
                    summarize(self.model_mean)
                    if self.model_mean is not None
                    else "same as true"
                ),
            ),
            ("true_variance", summarize(self.true_variance)),
            (
                "model_variance",
                (
                    summarize(self.model_variance)
                    if self.model_variance is not None
                    else "same as true"
                ),
            ),
            ("dataset generated", self._dataset is not None),
        ]
        items = "".join(
            f"<tr><th style='text-align:left;padding-right:8px'>{k}</th><td>{v}</td></tr>"
            for k, v in rows
        )
        return (
            "<table style='border-collapse:collapse'>"
            f"<caption style='text-align:left;font-weight:bold;padding-bottom:4px'>SyntheticForecasts</caption>"
            f"{items}"
            "</table>"
        )

    def __repr__(self) -> str:
        def summarize(arr):
            arr_np = np.asarray(arr)
            if arr_np.ndim == 0 or np.all(arr_np == arr_np.flat[0]):
                return arr_np.item() if arr_np.ndim == 0 else arr_np.flat[0]
            return f"var={float(arr_np.var()):.3f}"

        return (
            "SyntheticForecasts("
            f"n_timesteps={self.n_timesteps}, "
            f"m_ensemble_members={self.m_ensemble_members}, "
            f"true_mean={summarize(self.true_mean)}, "
            f"model_mean={summarize(self.model_mean) if self.model_mean is not None else None}, "
            f"distribution='{self.distribution}', "
            f"true_variance={summarize(self.true_variance)}, "
            f"model_variance={summarize(self.model_variance) if self.model_variance is not None else None}, "
            f"dataset_generated={self._dataset is not None}"
            ")"
        )


class ToySpreadErrorModel(SyntheticForecasts):
    """Backward compatibility alias for the previous name."""


def _unwrap_dataset(obj):
    """Return an xr.Dataset if a SyntheticForecasts object was provided, generating if needed."""
    if isinstance(obj, SyntheticForecasts):
        if obj._dataset is None or "forecast" not in obj._dataset:
            # Auto-generate with members so evaluation utilities work without manual calls.
            return obj.to_dataset(keep_members=True)
        return obj.dataset
    return obj


def generate_time_series(
    n_timesteps: int,
    *,
    variance: (
        str | Iterable[float] | Callable[[np.random.Generator, int], np.ndarray]
    ) = "medium",
    mean: (
        str
        | float
        | Iterable[float]
        | Tuple[str, float]
        | Callable[[np.random.Generator, int], np.ndarray]
    ) = "medium",
    random_seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convenience helper to produce paired variance/mean series.
    Uses chi-squared and normal defaults; for finer control prefer sample_variance_series
    and sample_mean_series directly.
    """
    rng = np.random.default_rng(random_seed)

    def _ensure_len(arr, name):
        arr = np.asarray(arr)
        if arr.ndim == 0:
            return np.full(n_timesteps, float(arr))
        assert arr.size == n_timesteps, f"{name} must have length {n_timesteps}"
        return arr

    # Variance
    if isinstance(variance, str):
        var_series = sample_variance_series(
            n_timesteps, style=variance, random_seed=random_seed, rng=rng
        )
    elif callable(variance):
        var_series = variance(rng, n_timesteps)
    else:
        var_series = variance
    var_series = _ensure_len(var_series, "variance")

    # Mean
    if isinstance(mean, str):
        mean_series = sample_mean_series(
            n_timesteps, style=mean, random_seed=random_seed, rng=rng
        )
    elif isinstance(mean, tuple):
        dist, arg = mean
        if dist != "normal":
            raise ValueError("Only ('normal', std) tuples are supported for mean.")
        mean_series = rng.normal(loc=0.0, scale=arg, size=n_timesteps)
    elif callable(mean):
        mean_series = mean(rng, n_timesteps)
    else:
        mean_series = mean
    mean_series = _ensure_len(mean_series, "mean")

    return var_series, mean_series


def create_sample_dataset(
    n_timesteps: int,
    m_ensemble_members: int,
    true_variance: Iterable[float],
    model_variance: Optional[Iterable[float]] = None,
    keep_members: bool = False,
    true_mean: float | Tuple["str", float] = 0.0,
    model_mean: Optional[float | Tuple["str", float]] = None,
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
        true_mean (float or tuple): Mean for truth generation (scalar or ('normal', std)).
        model_mean (float or tuple): Optional mean for ensemble generation; defaults to true_mean if None.
        keep_members (bool): Whether to keep individual ensemble members in the dataset. Defaults to False.
        random_seed (int): Random seed for reproducibility. Defaults to 42.
    Returns:
        xarray.Dataset: A dataset containing ensemble mean/variance and truth metadata.
    """
    model = SyntheticForecasts(
        n_timesteps=n_timesteps,
        m_ensemble_members=m_ensemble_members,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution=distribution,
    )
    return model.to_dataset(keep_members=keep_members, random_seed=random_seed)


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
    dataset = _unwrap_dataset(dataset)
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
    forecast: xr.DataArray | xr.Dataset | SyntheticForecasts,
    analysis: xr.DataArray | xr.Dataset | None = None,
    ens_dim="number",
    spread_unbiased: bool = True,
    error_unbiased: bool = True,
) -> xr.Dataset:
    """
    Compute ensemble variance and squared error between ensemble mean and analysis.

    Args:
        forecast (xr.DataArray or xr.Dataset): Forecast ensemble with an ensemble dimension.
        analysis (xr.DataArray or xr.Dataset): Analysis data without an ensemble dimension. If ``forecast`` is a
            :class:`ToySpreadErrorModel` or a Dataset containing ``forecast``/``obs``, this may be omitted.
        ens_dim (str): Name of the ensemble dimension in the forecast data. Defaults to "number".
        spread_unbiased (bool): Whether to apply Bessel's correction to the ensemble variance. Defaults to True.
        error_unbiased (bool): Whether to apply a correction factor to the squared error. Defaults to True.

    Returns:
        xr.Dataset: A dataset containing the ensemble variance, squared error, and ensemble size.
    """
    if isinstance(forecast, SyntheticForecasts):
        ds = forecast.dataset
        if "forecast" not in ds:
            raise ValueError(
                "SyntheticForecasts dataset missing 'forecast'; regenerate with keep_members=True."
            )
        forecast = ds["forecast"]
        if analysis is None:
            analysis = ds.get("obs")
    elif isinstance(forecast, xr.Dataset):
        ds = _unwrap_dataset(forecast)
        if "forecast" not in ds:
            raise ValueError(
                "Dataset must contain a 'forecast' variable when passed to spread_error_stats."
            )
        if analysis is None:
            analysis = ds.get("obs")
        forecast = ds["forecast"]

    if analysis is None:
        raise ValueError(
            "analysis is required when not present in the provided dataset."
        )
    if isinstance(analysis, xr.Dataset):
        if "obs" in analysis:
            analysis = analysis["obs"]
        elif len(analysis.data_vars) == 1:
            analysis = analysis[list(analysis.data_vars)[0]]
        else:
            raise ValueError(
                "Unable to infer analysis variable from Dataset; pass a DataArray instead."
            )

    if ens_dim not in forecast.dims:
        if "member" in forecast.dims:
            ens_dim = "member"
        else:
            raise ValueError(f"Ensemble dimension '{ens_dim}' not found in forecast.")

    ens_mean = forecast.mean(dim=ens_dim)
    ens_var = forecast.var(dim=ens_dim, ddof=1 if spread_unbiased else 0)
    ens_size = forecast.sizes[ens_dim]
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


def skewnorm_loc_scale_from_mean_var(mean, var, a):
    mean = np.asarray(mean)
    var = np.asarray(var)

    delta = a / np.sqrt(1.0 + a * a)
    alpha = delta * np.sqrt(2.0 / np.pi)
    beta = 1.0 - 2.0 * (delta * delta) / np.pi  # > 0

    scale = np.sqrt(var / beta)
    loc = mean - scale * alpha
    return loc, scale
