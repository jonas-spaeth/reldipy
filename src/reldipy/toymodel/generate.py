from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm, skewnorm

_DEFAULT_VARIANCE_STYLES = {
    "x-large": lambda rng, n: rng.chisquare(df=3, size=n) / 3,
    "large": lambda rng, n: rng.chisquare(df=7, size=n) / 7,
    "medium": lambda rng, n: rng.chisquare(df=30, size=n) / 30,
    "small": lambda rng, n: rng.chisquare(df=150, size=n) / 150,
}

_DEFAULT_MEAN_STYLES = {
    "large": lambda rng, n, loc=0.0: rng.normal(loc=loc, scale=0.5, size=n),
    "medium": lambda rng, n, loc=0.0: rng.normal(loc=loc, scale=0.15, size=n),
    "small": lambda rng, n, loc=0.0: rng.normal(loc=loc, scale=0.05, size=n),
}


def _get_style(styles: dict[str, Callable], style: str, what: str) -> Callable:
    try:
        return styles[style]
    except KeyError as e:
        raise ValueError(f"Unknown style '{style}' for {what}.") from e


def sample_variance_series(
    n_timesteps: int,
    *,
    style: str = "medium",
    distribution: str = "chisquare",
    df: float | None = None,
    random_seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generate a variance time series of length ``n_timesteps``.

    Defaults use chi-squared draws scaled by df for small/medium/large variability.
    """
    rng = rng or np.random.default_rng(random_seed)

    if distribution == "chisquare" and df is None:
        generator = _get_style(_DEFAULT_VARIANCE_STYLES, style, "variance")
        return generator(rng, n_timesteps)

    if distribution == "chisquare":
        return rng.chisquare(df=df, size=n_timesteps) / df

    if distribution == "normal":
        # interpret df as variance if provided; otherwise style sets variance
        var_map = {"large": 0.5, "medium": 0.15, "small": 0.05}
        variance = df if df is not None else var_map.get(style, None)
        if variance is None:
            raise ValueError(f"Unknown style '{style}' for variance.")
        return rng.normal(loc=0.0, scale=np.sqrt(variance), size=n_timesteps) ** 2

    raise ValueError(f"Unsupported variance distribution '{distribution}'.")


def sample_mean_series(
    n_timesteps: int,
    *,
    style: str = "medium",
    distribution: str = "normal",
    loc: float = 0.0,
    scale: float | None = None,
    random_seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generate a mean time series of length ``n_timesteps``.

    Defaults are normal draws with small/medium/large variability (std dev).
    """
    rng = rng or np.random.default_rng(random_seed)

    if distribution != "normal":
        raise ValueError(f"Unsupported mean distribution '{distribution}'.")

    # Explicit override always wins
    if scale is not None:
        return rng.normal(loc=loc, scale=scale, size=n_timesteps)

    # Otherwise dispatch via style
    generator = _get_style(_DEFAULT_MEAN_STYLES, style, "mean")
    return generator(rng, n_timesteps, loc=loc)


# class SyntheticForecasts:
#     """Simulates toy ensemble/observation datasets and exposes them as xarray."""

#     DEFAULT_VARIABLE_ORDER = [
#         "forecast",
#         "obs",
#         "ens_mean",
#         "true_mean",
#         "ens_variance",
#         "true_variance",
#         "ens_p_interval",
#         "true_p_interval",
#         "obs_interval_indicator",
#     ]

#     def __init__(
#         self,
#         n_timesteps: int,
#         m_ensemble_members: int,
#         true_variance: Iterable[float],
#         model_variance: Iterable[float] | None = None,
#         true_mean: float | tuple["str", float] = 0.0,
#         model_mean: float | tuple["str", float] | None = None,
#         distribution: str = "normal",
#         probability_intervals: (
#             Iterable[tuple[float | None, float | None]] | None
#         ) = None,
#     ) -> None:
#         self.n_timesteps = n_timesteps
#         self.m_ensemble_members = m_ensemble_members
#         self.true_variance_spec = true_variance
#         self.model_variance_spec = model_variance
#         self.true_mean_spec = true_mean
#         self.model_mean_spec = model_mean
#         self.distribution = distribution
#         self.probability_intervals = (
#             None
#             if probability_intervals is None
#             else [
#                 (
#                     None if lo is None else float(lo),
#                     None if hi is None else float(hi),
#                 )
#                 for lo, hi in probability_intervals
#             ]
#         )
#         # Preserve original constructor arguments for reprs/backward compat
#         self.true_variance = true_variance
#         self.model_variance = model_variance
#         self.true_mean = true_mean
#         self.model_mean = model_mean
#         self._dataset: xr.Dataset | None = None

#         if self.distribution == "skewnormal":
#             self.skew_a = 10

#     @property
#     def dataset(self) -> xr.Dataset:
#         if self._dataset is None:
#             raise ValueError("Dataset not generated yet; call to_dataset() first.")
#         return self._dataset

#     def _make_rng(self, seed: int) -> np.random.Generator:
#         return np.random.default_rng(seed)

#     def _series(self, spec, name: str, rng: np.random.Generator) -> np.ndarray:
#         if isinstance(spec, str):
#             renderer = _DEFAULT_VARIANCE_STYLES.get(spec) or _DEFAULT_MEAN_STYLES.get(
#                 spec
#             )
#             if renderer is None:
#                 raise ValueError(f"Unknown spec '{spec}' for {name}.")
#             return renderer(rng, self.n_timesteps)
#         if callable(spec):
#             return spec(rng, self.n_timesteps)
#         arr = np.asarray(spec)
#         if arr.ndim == 0:
#             return np.full(self.n_timesteps, float(arr))
#         if arr.size != self.n_timesteps:
#             raise ValueError(f"{name} must have length {self.n_timesteps}.")
#         return arr

#     def _mean_series(self, spec, rng: np.random.Generator, label: str) -> np.ndarray:
#         if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
#             kind, arg = spec
#             if kind != "normal":
#                 raise ValueError("Only normal mean shifts supported (kind='normal').")
#             return rng.normal(loc=0.0, scale=arg, size=self.n_timesteps)
#         if isinstance(spec, (int, float)):
#             return np.full(self.n_timesteps, float(spec))
#         return self._series(spec, label, rng)

#     def _draw(
#         self, rng: np.random.Generator, mean: float, variance: float, size: int
#     ) -> np.ndarray:
#         if self.distribution == "normal":
#             return rng.normal(loc=mean, scale=np.sqrt(variance), size=size)
#         if self.distribution == "uniform":
#             half_width = np.sqrt(3 * variance)
#             a, b = mean - half_width, mean + half_width
#             return rng.uniform(a, b, size=size)
#         if self.distribution == "skewnormal":
#             a = float(self.skew_a)  # store on self
#             loc, scale = skewnorm_loc_scale_from_mean_var(mean, variance, a)
#             return skewnorm.rvs(a, loc=loc, scale=scale, size=size, random_state=rng)
#         raise ValueError(f"Unsupported distribution '{self.distribution}'.")

#     def _interval_bounds(self):
#         """
#         Return interval bounds and population probabilities for fixed thresholds.
#         """
#         if self.probability_intervals is None:
#             return None
#         if len(self.probability_intervals) == 0:
#             return None

#         lows = np.array(
#             [
#                 (-np.inf if lo is None else float(lo))
#                 for lo, _ in self.probability_intervals
#             ]
#         )
#         highs = np.array(
#             [
#                 (np.inf if hi is None else float(hi))
#                 for _, hi in self.probability_intervals
#             ]
#         )

#         if np.any(highs <= lows):
#             raise ValueError(
#                 "Interval bounds must satisfy low < high for all intervals."
#             )

#         interval_index = pd.IntervalIndex.from_tuples(
#             list(zip(lows, highs)), closed="right"
#         )
#         return interval_index, lows, highs

#     def _simulate(self, rng: np.random.Generator, keep_members: bool):
#         true_var = self._series(self.true_variance_spec, "true_variance", rng)
#         model_var = (
#             self._series(self.model_variance_spec, "model_variance", rng)
#             if self.model_variance_spec is not None
#             else true_var
#         )

#         true_mean = self._mean_series(self.true_mean_spec, rng, "true_mean")
#         model_mean = (
#             self._mean_series(self.model_mean_spec, rng, "model_mean")
#             if self.model_mean_spec is not None
#             else true_mean
#         )

#         ens_means = []
#         ens_vars = []
#         truths = []
#         members = [] if keep_members else None

#         for m_mean, t_mean, m_var, t_var in zip(
#             model_mean, true_mean, model_var, true_var
#         ):
#             samples = self._draw(rng, m_mean, m_var, self.m_ensemble_members)
#             truth = self._draw(rng, t_mean, t_var, 1)
#             ens_means.append(samples.mean())
#             ens_vars.append(samples.var(ddof=1))
#             truths.append(truth.squeeze())
#             if keep_members and members is not None:
#                 members.append(samples)

#         data = dict(
#             ens_mean=np.array(ens_means),
#             ens_variance=np.array(ens_vars),
#             true_variance=true_var,
#             true_mean=true_mean,
#             obs=np.array(truths),
#         )
#         if self.model_variance_spec is not None:
#             data["model_variance"] = model_var
#         if self.model_mean_spec is not None:
#             data["model_mean"] = model_mean
#         members_arr = (
#             np.array(members) if keep_members and members is not None else None
#         )
#         return data, members_arr

#     def to_dataset(
#         self, *, keep_members: bool = True, random_seed: int = 42
#     ) -> xr.Dataset:
#         rng = self._make_rng(random_seed)
#         data, members = self._simulate(rng, keep_members=keep_members)
#         ds = xr.Dataset(
#             {
#                 k: ("time", v)
#                 for k, v in data.items()
#                 if k not in {"model_variance", "model_mean"}
#             },
#             coords=dict(time=np.arange(self.n_timesteps)),
#         )
#         if "model_variance" in data:
#             ds["model_variance"] = ("time", data["model_variance"])
#         if "model_mean" in data:
#             ds["model_mean"] = ("time", data["model_mean"])

#         interval_data = self._interval_bounds()
#         if interval_data is not None:
#             interval_index, lows, highs = interval_data
#             ds = ds.assign_coords(interval=("interval", interval_index))

#             # Population probability using the known distribution
#             if self.distribution == "normal":
#                 sd = np.sqrt(data["true_variance"])
#                 cdf_high = norm.cdf(highs[:, None], loc=data["true_mean"], scale=sd)
#                 cdf_low = norm.cdf(lows[:, None], loc=data["true_mean"], scale=sd)
#                 pop_probs = cdf_high - cdf_low
#             elif self.distribution == "uniform":
#                 half_width = np.sqrt(3 * data["true_variance"])
#                 a = data["true_mean"] - half_width
#                 b = data["true_mean"] + half_width

#                 def _uniform_cdf(x):
#                     return np.clip((x - a) / (b - a), 0.0, 1.0)

#                 pop_probs = _uniform_cdf(highs[:, None]) - _uniform_cdf(lows[:, None])
#             elif self.distribution == "skewnormal":
#                 loc, scale = skewnorm_loc_scale_from_mean_var(
#                     data["true_mean"], data["true_variance"], a=self.skew_a
#                 )
#                 cdf_high = skewnorm.cdf(
#                     highs[:, None],
#                     a=self.skew_a,
#                     loc=loc[None, :],
#                     scale=scale[None, :],
#                 )
#                 cdf_low = skewnorm.cdf(
#                     lows[:, None], a=self.skew_a, loc=loc[None, :], scale=scale[None, :]
#                 )
#                 pop_probs = cdf_high - cdf_low
#             else:
#                 raise ValueError(
#                     f"Unsupported distribution '{self.distribution}' for interval probabilities."
#                 )

#             ds["true_p_interval"] = (("interval", "time"), pop_probs)

#             obs_vals = data["obs"]  # numpy array (time,)
#             obs_in = (obs_vals[None, :] > lows[:, None]) & (
#                 obs_vals[None, :] <= highs[:, None]
#             )
#             ds["obs_interval_indicator"] = (("interval", "time"), obs_in.astype(float))

#             if keep_members and members is not None:
#                 members_arr = np.asarray(members)  # shape (time, member)
#                 interval_mask = (members_arr[None, :, :] > lows[:, None, None]) & (
#                     members_arr[None, :, :] <= highs[:, None, None]
#                 )
#                 ds["ens_p_interval"] = (
#                     ("interval", "time"),
#                     interval_mask.mean(axis=2),
#                 )

#         if keep_members and members is not None:
#             ds["forecast"] = (
#                 ("time", "member"),
#                 members,
#             )

#         # final sorting of variables
#         var_order = [v for v in self.DEFAULT_VARIABLE_ORDER if v in ds.data_vars]
#         other_vars = [v for v in ds.data_vars if v not in var_order]
#         ds = ds[[*var_order, *other_vars]]

#         self._dataset = ds
#         return ds

#     def spread_error(
#         self,
#         analysis: xr.DataArray | None = None,
#         ens_dim: str = "member",
#         spread_unbiased: bool = True,
#         error_unbiased: bool = True,
#     ) -> xr.Dataset:
#         """
#         Convenience wrapper around spread_error_stats using the generated dataset.
#         """
#         ds = self.dataset
#         if "forecast" not in ds:
#             raise ValueError(
#                 "Forecast members not kept; regenerate with keep_members=True."
#             )
#         analysis_da = analysis if analysis is not None else ds.get("obs")
#         if analysis_da is None:
#             raise ValueError(
#                 "Analysis data required; provide `analysis` or ensure 'obs' exists."
#             )
#         return spread_error_stats(
#             ds["forecast"],
#             analysis_da,
#             ens_dim=ens_dim,
#             spread_unbiased=spread_unbiased,
#             error_unbiased=error_unbiased,
#         )

#     # Friendly representations for notebooks and logs
#     def _repr_html_(self) -> str:
#         def summarize(arr):
#             arr_np = np.asarray(arr)
#             if arr_np.ndim == 0 or np.all(arr_np == arr_np.flat[0]):
#                 return arr_np.item() if arr_np.ndim == 0 else arr_np.flat[0]
#             return f"var={float(arr_np.var()):.3f}"

#         rows = [
#             ("timesteps", self.n_timesteps),
#             ("ensemble members", self.m_ensemble_members),
#             ("distribution", self.distribution),
#             ("true_mean", summarize(self.true_mean)),
#             (
#                 "model_mean",
#                 (
#                     summarize(self.model_mean)
#                     if self.model_mean is not None
#                     else "same as true"
#                 ),
#             ),
#             ("true_variance", summarize(self.true_variance)),
#             (
#                 "model_variance",
#                 (
#                     summarize(self.model_variance)
#                     if self.model_variance is not None
#                     else "same as true"
#                 ),
#             ),
#             ("dataset generated", self._dataset is not None),
#         ]
#         items = "".join(
#             f"<tr><th style='text-align:left;padding-right:8px'>{k}</th><td>{v}</td></tr>"
#             for k, v in rows
#         )
#         return (
#             "<table style='border-collapse:collapse'>"
#             f"<caption style='text-align:left;font-weight:bold;padding-bottom:4px'>SyntheticForecasts</caption>"
#             f"{items}"
#             "</table>"
#         )

#     def __repr__(self) -> str:
#         def summarize(arr):
#             arr_np = np.asarray(arr)
#             if arr_np.ndim == 0 or np.all(arr_np == arr_np.flat[0]):
#                 return arr_np.item() if arr_np.ndim == 0 else arr_np.flat[0]
#             return f"var={float(arr_np.var()):.3f}"

#         return (
#             "SyntheticForecasts("
#             f"n_timesteps={self.n_timesteps}, "
#             f"m_ensemble_members={self.m_ensemble_members}, "
#             f"true_mean={summarize(self.true_mean)}, "
#             f"model_mean={summarize(self.model_mean) if self.model_mean is not None else None}, "
#             f"distribution='{self.distribution}', "
#             f"true_variance={summarize(self.true_variance)}, "
#             f"model_variance={summarize(self.model_variance) if self.model_variance is not None else None}, "
#             f"dataset_generated={self._dataset is not None}"
#             ")"
#         )


def _as_1d(name: str, x: float | Iterable[float] | np.ndarray, n: int) -> np.ndarray:
    """Convert scalar or length-n iterable to float array of shape (n,)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a scalar or 1D array.")
    if arr.size != n:
        raise ValueError(f"{name} must have length {n} (got {arr.size}).")
    return arr


def _interval_index(
    probability_intervals: Iterable[tuple[float | None, float | None]] | None,
) -> pd.IntervalIndex | None:
    if probability_intervals is None:
        return None
    intervals = list(probability_intervals)
    if len(intervals) == 0:
        return None

    lows = np.array([(-np.inf if lo is None else float(lo)) for lo, _ in intervals])
    highs = np.array([(np.inf if hi is None else float(hi)) for _, hi in intervals])

    if np.any(highs <= lows):
        raise ValueError("Interval bounds must satisfy low < high for all intervals.")

    return pd.IntervalIndex.from_tuples(list(zip(lows, highs)), closed="right")


@dataclass
class SyntheticForecasts:
    """
    Simulate a toy ensemble forecast + observation dataset and expose it as xarray.

    Parameters
    ----------
    n_timesteps : int
        Number of forecast cases (time steps).
    m_ensemble_members : int
        Number of ensemble members per case.
    true_variance : float or array-like of shape (n_timesteps,)
        Observation (truth) variance per case.
    true_mean : float or array-like of shape (n_timesteps,), optional
        Observation (truth) mean per case.
    model_variance : float or array-like of shape (n_timesteps,), optional
        Forecast model variance per case. If None, equals ``true_variance``.
    model_mean : float or array-like of shape (n_timesteps,), optional
        Forecast model mean per case. If None, equals ``true_mean``.
    distribution : {"normal", "uniform", "skewnormal"}, optional
        Distribution used for both truth and ensemble members.
    probability_intervals : iterable of (low, high) pairs, optional
        Interval thresholds. Use None for open bounds (e.g., (None, 0.0)).
        If provided, the dataset includes population probabilities, ensemble
        probabilities, and an observation indicator for each interval.
    skew_a : float, optional
        Skewness parameter for skew-normal distribution (only used if
        ``distribution="skewnormal"``).
    """

    n_timesteps: int
    m_ensemble_members: int
    true_variance: float | Iterable[float] | np.ndarray
    true_mean: float | Iterable[float] | np.ndarray = 0.0
    model_variance: float | Iterable[float] | np.ndarray | None = None
    model_mean: float | Iterable[float] | np.ndarray | None = None
    distribution: str = "normal"
    probability_intervals: Iterable[tuple[float | None, float | None]] | None = None
    skew_a: float = 10.0

    _dataset: xr.Dataset | None = None

    @property
    def dataset(self) -> xr.Dataset:
        if self._dataset is None:
            raise ValueError("Dataset not generated yet; call to_dataset() first.")
        return self._dataset

    def _draw(
        self, rng: np.random.Generator, mean: float, var: float, size: int
    ) -> np.ndarray:
        if var < 0:
            raise ValueError("Variance must be non-negative.")
        if self.distribution == "normal":
            return rng.normal(loc=mean, scale=np.sqrt(var), size=size)

        if self.distribution == "uniform":
            half_width = np.sqrt(3.0 * var)
            return rng.uniform(mean - half_width, mean + half_width, size=size)

        if self.distribution == "skewnormal":
            # NOTE: This assumes you have a helper that converts mean/var -> loc/scale for skewnorm.
            # If you already have skewnorm_loc_scale_from_mean_var, keep using it.
            loc, scale = skewnorm_loc_scale_from_mean_var(mean, var, a=self.skew_a)
            return skewnorm.rvs(
                self.skew_a, loc=loc, scale=scale, size=size, random_state=rng
            )

        raise ValueError(f"Unsupported distribution '{self.distribution}'.")

    def _simulate_members_and_obs(
        self,
        rng: np.random.Generator,
        true_mean: np.ndarray,
        true_var: np.ndarray,
        model_mean: np.ndarray,
        model_var: np.ndarray,
        keep_members: bool,
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        n, m = self.n_timesteps, self.m_ensemble_members

        ens_mean = np.empty(n, dtype=float)
        ens_var = np.empty(n, dtype=float)
        obs = np.empty(n, dtype=float)
        members = np.empty((n, m), dtype=float) if keep_members else None

        for t in range(n):
            mem = self._draw(rng, model_mean[t], model_var[t], size=m)
            y = self._draw(rng, true_mean[t], true_var[t], size=1).item()

            ens_mean[t] = float(mem.mean())
            ens_var[t] = float(mem.var(ddof=1))
            obs[t] = float(y)
            if members is not None:
                members[t, :] = mem

        data = {
            "obs": obs,
            "ens_mean": ens_mean,
            "ens_variance": ens_var,
            "true_mean": true_mean,
            "true_variance": true_var,
            "model_mean": model_mean,
            "model_variance": model_var,
        }
        return data, members

    def _add_interval_diagnostics(
        self,
        ds: xr.Dataset,
        data: dict[str, np.ndarray],
        members: np.ndarray | None,
        interval_index: pd.IntervalIndex,
    ) -> xr.Dataset:
        lows = interval_index.left.to_numpy(dtype=float)
        highs = interval_index.right.to_numpy(dtype=float)

        ds = ds.assign_coords(interval=("interval", interval_index))

        # Observation indicator per interval
        obs_vals = data["obs"]  # (time,)
        obs_in = (obs_vals[None, :] > lows[:, None]) & (
            obs_vals[None, :] <= highs[:, None]
        )
        ds["obs_interval_indicator"] = (("interval", "time"), obs_in.astype(float))

        # Population probabilities under the *true* distribution
        mu = data["true_mean"]  # (time,)
        var = data["true_variance"]  # (time,)

        if self.distribution == "normal":
            sd = np.sqrt(var)
            cdf_hi = norm.cdf(highs[:, None], loc=mu[None, :], scale=sd[None, :])
            cdf_lo = norm.cdf(lows[:, None], loc=mu[None, :], scale=sd[None, :])
            pop_probs = cdf_hi - cdf_lo

        elif self.distribution == "uniform":
            half_width = np.sqrt(3.0 * var)
            a = mu - half_width
            b = mu + half_width

            def _ucdf(x: np.ndarray) -> np.ndarray:
                return np.clip((x - a[None, :]) / (b[None, :] - a[None, :]), 0.0, 1.0)

            pop_probs = _ucdf(highs[:, None]) - _ucdf(lows[:, None])

        elif self.distribution == "skewnormal":
            loc, scale = skewnorm_loc_scale_from_mean_var(mu, var, a=self.skew_a)
            cdf_hi = skewnorm.cdf(
                highs[:, None], a=self.skew_a, loc=loc[None, :], scale=scale[None, :]
            )
            cdf_lo = skewnorm.cdf(
                lows[:, None], a=self.skew_a, loc=loc[None, :], scale=scale[None, :]
            )
            pop_probs = cdf_hi - cdf_lo

        else:
            raise ValueError(
                f"Unsupported distribution '{self.distribution}' for interval probabilities."
            )

        ds["true_p_interval"] = (("interval", "time"), pop_probs)

        # Ensemble interval probabilities
        if members is not None:
            mask = (members[None, :, :] > lows[:, None, None]) & (
                members[None, :, :] <= highs[:, None, None]
            )
            ds["ens_p_interval"] = (("interval", "time"), mask.mean(axis=2))

        return ds

    def to_dataset(
        self, *, keep_members: bool = True, random_seed: int = 42
    ) -> xr.Dataset:
        rng = np.random.default_rng(random_seed)

        n = self.n_timesteps

        true_var = _as_1d("true_variance", self.true_variance, n)
        true_mean = _as_1d("true_mean", self.true_mean, n)

        model_var = _as_1d(
            "model_variance",
            self.model_variance if self.model_variance is not None else true_var,
            n,
        )
        model_mean = _as_1d(
            "model_mean",
            self.model_mean if self.model_mean is not None else true_mean,
            n,
        )

        data, members = self._simulate_members_and_obs(
            rng,
            true_mean=true_mean,
            true_var=true_var,
            model_mean=model_mean,
            model_var=model_var,
            keep_members=keep_members,
        )

        ds = xr.Dataset(
            {
                "obs": ("time", data["obs"]),
                "ens_mean": ("time", data["ens_mean"]),
                "ens_variance": ("time", data["ens_variance"]),
                "true_mean": ("time", data["true_mean"]),
                "true_variance": ("time", data["true_variance"]),
                "model_mean": ("time", data["model_mean"]),
                "model_variance": ("time", data["model_variance"]),
            },
            coords={"time": np.arange(n)},
        )

        if keep_members and members is not None:
            ds["forecast"] = (("time", "member"), members)

        interval_index = _interval_index(self.probability_intervals)
        if interval_index is not None:
            ds = self._add_interval_diagnostics(ds, data, members, interval_index)

        self._dataset = ds
        return ds


def create_sample_dataset(
    n_timesteps: int,
    m_ensemble_members: int,
    true_variance: Iterable[float],
    model_variance: Iterable[float] | None = None,
    keep_members: bool = False,
    true_mean: float | tuple[str, float] = 0.0,
    model_mean: float | tuple[str, float] | None = None,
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


def skewnorm_loc_scale_from_mean_var(mean, var, a):
    mean = np.asarray(mean)
    var = np.asarray(var)

    delta = a / np.sqrt(1.0 + a * a)
    alpha = delta * np.sqrt(2.0 / np.pi)
    beta = 1.0 - 2.0 * (delta * delta) / np.pi  # > 0

    scale = np.sqrt(var / beta)
    loc = mean - scale * alpha
    return loc, scale
