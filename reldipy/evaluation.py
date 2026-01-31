from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt

try:
    import ultraplot as uplt
except ImportError:
    uplt = None

from .core import (
    SyntheticForecasts,
    _unwrap_dataset,
    quantile_transform,
    spread_error_stats,
)


try:
    from .plotting import add_1to1_line
except ImportError:

    def add_1to1_line(ax, lims=None, **kwargs):
        # Minimal fallback: draw y=x in current limits
        if lims is None:
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            lims = (min(xmin, ymin), max(xmax, ymax))
        ax.plot(
            [lims[0], lims[1]], [lims[0], lims[1]], **({"lw": 0.8, "c": "k"} | kwargs)
        )


def _slope(x: xr.DataArray, y: xr.DataArray, dim: str) -> xr.DataArray:
    xm, ym = x.mean(dim), y.mean(dim)
    cov = ((x - xm) * (y - ym)).mean(dim)
    var = ((x - xm) ** 2).mean(dim)
    return cov / var


def _bin_xy(
    dataset: xr.Dataset,
    *,
    bins: int | Iterable[float],
    dim: str = "time",
    bin_source: Optional[xr.DataArray] = None,
) -> tuple[xr.Dataset, str]:
    """
    Bin x/y along ``dim`` either into equally populated bins (int) using quantile ranks
    or fixed edges (iterable). Returns (dataset_binned, bin_dim_name).
    """
    source = bin_source if bin_source is not None else dataset
    if isinstance(source, xr.Dataset):
        # choose first variable if dataset provided
        source_var = next(iter(source.data_vars))
        source = source[source_var]
    if isinstance(bins, int):
        q_vals = quantile_transform(source, dim=dim, method="average").rename("rank")
        edges = np.linspace(0.0, 1.0, bins + 1)
        grouped = dataset.groupby_bins(q_vals, bins=edges, include_lowest=True)
    elif isinstance(bins, str) and bins == "unique":
        grouped = dataset.groupby(bin_source.rename(bin_source.name + "_bins"))
    else:
        edges = np.asarray(list(bins))
        grouped = dataset.groupby_bins(source, bins=edges, include_lowest=True)

    reduced = grouped.mean(dim=dim)
    bin_dim = [d for d in reduced.dims if d.endswith("_bins")]
    if not bin_dim and isinstance(bins, str) and bins == "unique":
        bin_dim = ["rank_bins"]
    if not bin_dim:
        bin_dim = [next(iter(reduced.dims))]
    bin_dim_name = bin_dim[0]
    return reduced, bin_dim_name


def _one_to_one_from_data(ax, xdata, ydata):
    xmin, xmax = np.nanmin(xdata), np.nanmax(xdata)
    ymin, ymax = np.nanmin(ydata), np.nanmax(ydata)
    lim_min = min(xmin, ymin)
    lim_max = max(xmax, ymax)
    add_1to1_line(ax, lims=(lim_min, lim_max))


def reliability_ratio(
    variance_signal: xr.DataArray, variance_noise: xr.DataArray
) -> xr.DataArray:
    return variance_signal / (variance_signal + variance_noise)


def _attach_population_diagnostics(
    target: xr.Dataset,
    source: xr.Dataset | xr.DataArray,
    *,
    ens_mean: Optional[xr.DataArray] = None,
    ens_variance: Optional[xr.DataArray] = None,
) -> xr.Dataset:
    if not isinstance(source, xr.Dataset):
        return target

    model_mean = source.get("model_mean")
    model_variance = source.get("model_variance")
    if model_mean is not None:
        target["model_mean"] = model_mean
        if ens_mean is not None:
            target["eps_mean"] = ens_mean - model_mean
    if model_variance is not None and ens_variance is not None:
        target["model_variance"] = model_variance
        eps = ens_variance - model_variance
        target["eps_variance"] = eps
        var_signal = model_variance.var(dim="time", ddof=1)
        var_noise = eps.var(dim="time", ddof=1)
        target["reliability_ratio"] = reliability_ratio(var_signal, var_noise)

    # true_mean = source.get("true_mean")
    # true_variance = source.get("true_variance")
    # if true_mean is not None:
    #     target["true_mean"] = true_mean
    #     if ens_mean is not None:
    #         target["eps_mean"] = ens_mean - true_mean
    # if true_variance is not None and ens_variance is not None:
    #     target["true_variance"] = true_variance
    #     eps = ens_variance - true_variance
    #     target["eps_variance"] = eps
    #     var_signal = true_variance.var(dim="time", ddof=1)
    #     var_noise = eps.var(dim="time", ddof=1)
    #     target["reliability_ratio"] = reliability_ratio(var_signal, var_noise)
    return target


def _axis_factory(plot_multiple: str, n: int, ax, fig_kws: dict):
    if plot_multiple == "hue":
        if ax is not None:
            return [ax]
        if uplt is not None:
            _, axis = uplt.subplots(1, 1, **fig_kws)
        else:
            _, axis = plt.subplots(1, 1, **fig_kws)
        return [axis]

    if ax is not None:
        axes = ax
    elif uplt is not None:
        _, axes = uplt.subplots(1, n, **fig_kws)
    else:
        _, axes = plt.subplots(1, n, **fig_kws)
    axes_list = axes if isinstance(axes, (np.ndarray, list, tuple)) else [axes]
    if len(axes_list) < n:
        raise ValueError("Not enough axes provided for column plot.")
    return axes_list


def _binned_keys(
    ds: xr.Dataset, x_candidates: list[str], y_key: str
) -> tuple[Optional[str], Optional[str]]:
    x_key = next(
        (f"binned_{name}" for name in x_candidates if name and f"binned_{name}" in ds),
        None,
    )
    y_key_binned = f"binned_{y_key}" if f"binned_{y_key}" in ds else None
    return x_key, y_key_binned


def _plot_series(
    ax,
    ds: xr.Dataset,
    *,
    x_raw: xr.DataArray,
    y_raw: xr.DataArray,
    label: str,
    plot_kws: dict,
    scatter: bool,
    scatter_kws: dict,
    x_binned_key: Optional[str],
    y_binned_key: Optional[str],
):
    if x_binned_key and y_binned_key:
        ax.plot(ds[x_binned_key], ds[y_binned_key], marker="o", label=label, **plot_kws)
        _one_to_one_from_data(ax, ds[x_binned_key], ds[y_binned_key])
    else:
        ax.scatter(x_raw, y_raw, alpha=0.6, label=label, **plot_kws)
        _one_to_one_from_data(ax, x_raw, y_raw)
    if scatter:
        ax.scatter(x_raw, y_raw, **scatter_kws)


def ci_from_bootstrap(data, alpha=0.05, iteration_dim="iteration"):
    raw = data.isel({iteration_dim: 0})
    lower = data.quantile(dim=iteration_dim, q=alpha / 2)
    upper = data.quantile(dim=iteration_dim, q=1 - alpha / 2)
    errors = np.abs(np.asarray([raw - lower, upper - raw]))
    return raw, errors


def squared_error(
    ens_mean: xr.DataArray,
    obs: xr.DataArray,
    n_member: int,
    unbiased: bool = True,
) -> xr.DataArray:
    """
    Compute squared-error terms from ensemble mean and observations.
    """
    raw_se = (ens_mean - obs) ** 2
    if unbiased:
        unbias_se = (n_member / (n_member + 1.0)) * raw_se
        return unbias_se
    else:
        return raw_se


@dataclass
class SyntheticEvaluation:
    """
    Base class for evaluations that operate on synthetic forecasts or plain
    xarray datasets containing ``forecast`` and ``obs`` variables.
    Supports single or multiple datasets.
    """

    data: xr.Dataset
    variable_for_conditioning: str
    variable_for_evaluation: str
    ens_dim: str = "member"
    bins: Optional[int | Iterable[float]] = None
    data_global_mean: Optional[xr.Dataset] = None
    data_binned_mean: Optional[xr.Dataset] = None
    data_binned_count: Optional[xr.Dataset] = None

    def __init__(
        self,
        data: xr.Dataset | xr.DataArray | xr.DataTree,
        *,
        variable_for_conditioning: str,
        variable_for_evaluation: str,
        ens_dim: str = "member",
        case_dim: str = "time",
        bins: Optional[int | Iterable[float]] = None,
    ):
        self.data = data
        self.variable_for_conditioning = variable_for_conditioning
        self.variable_for_evaluation = variable_for_evaluation
        self.ens_dim = ens_dim
        self.case_dim = case_dim
        self.bins = bins

        self.data_global_mean = self.attach_overall_stats_to_data(self.data)
        if bins is not None:
            self.data_binned_mean = self.attach_binned_stats_to_data(self.data)

    # def __post_init__(self):
    #     if isinstance(self.data, Mapping) and not isinstance(self.data, xr.Dataset):
    #         self._labels = [str(k) for k in self.data.keys()]
    #         self._items = [_unwrap_dataset(v) for v in self.data.values()]
    #     elif isinstance(self.data, (list, tuple)):
    #         self._items = [_unwrap_dataset(d) for d in self.data]
    #         self._labels = [f"dataset {i+1}" for i in range(len(self._items))]
    #     else:
    #         self._items = [_unwrap_dataset(self.data)]
    #         self._labels = ["dataset 1"]

    def attach_overall_stats_to_data(self, data):
        if isinstance(data, xr.Dataset):
            ds = data
            ds_global_mean = ds.mean(dim=self.case_dim)
            return ds_global_mean
        else:
            raise NotImplementedError

    def attach_binned_stats_to_data(
        self, data, aggregation="mean", aggregation_kws=None
    ):
        if isinstance(data, xr.Dataset):
            ds = data
            bins = self.bins

            # Case 1: unique values as bins

            if isinstance(bins, str) and (bins == "unique"):
                ds_binned = ds.groupby(
                    self.variable_for_conditioning,
                )

            # Case 2: number of bins specified, use quantile ranks
            elif isinstance(bins, int):
                data_for_conditioning_ranked = quantile_transform(
                    ds[self.variable_for_conditioning],
                    dim=self.case_dim,
                    method="average",
                )
                edges = np.linspace(0.0, 1.0, bins + 1)
                ds_binned = ds.groupby_bins(
                    data_for_conditioning_ranked, bins=edges, include_lowest=True
                )
            # Case 3: fixed bin edges specified
            elif isinstance(bins, Iterable):
                ds_binned = ds.groupby_bins(
                    self.variable_for_conditioning, bins=bins, include_lowest=True
                )
            # Other cases: error
            else:
                raise ValueError("bins must be int, an iterable of floats, or 'unique'")

            if aggregation == "mean":
                ds_binned_mean = ds_binned.mean(
                    dim=self.case_dim, fill_value=np.nan, **(aggregation_kws or {})
                )
            else:
                ds_binned_mean = ds_binned.__getattribute__(aggregation)(
                    dim=self.case_dim, **(aggregation_kws or {})
                )
            self.data_binned_count = ds_binned.count(dim=self.case_dim, fill_value=0)

            return ds_binned_mean
        else:
            raise NotImplementedError

    def get_bins(self):
        if isinstance(self.bins, int):
            # compute quantile edges
            return np.linspace(0.0, 1.0, self.bins + 1)
        elif isinstance(self.bins, str):
            if self.bins == "unique":
                return self.bins
            raise ValueError("bins string must be 'unique'")
        elif isinstance(self.bins, Iterable):
            return np.asarray(list(self.bins), dtype=float)
        else:
            raise ValueError("bins must be int, an iterable of floats, or 'unique'")

    def _get_analysis(self, obj) -> xr.DataArray:
        if isinstance(obj, xr.DataArray):
            raise ValueError("Analysis variable not provided for DataArray input.")
        if "obs" in obj:
            return obj["obs"]
        raise ValueError("Dataset must include an 'obs' variable for analysis.")

    def evaluate(self) -> xr.Dataset:
        raise NotImplementedError

    def plot_binned_means(
        self,
        *args,
        x=None,
        y=None,
        ax=None,
        draw_1to1_line=True,
        scatter=False,
        errors=False,
        error_kw=None,
        **kwargs,
    ):
        if ax is None:
            fig, ax = uplt.subplots()
        else:
            fig = ax.figure

        if (x is None) and (self.data_binned_mean is not None):
            print("x was None, using binned data for x")
            x = self.data_binned_mean[self.variable_for_conditioning]
        if (y is None) and (self.data_binned_mean is not None):
            y = self.data_binned_mean[self.variable_for_evaluation]

        default_kwargs = {
            "marker": "o",
            "linestyle": "-",
            "alpha": 0.8,
            "markersize": 5,
        }

        if errors:
            assert (
                "iteration" in self.data_binned_mean.dims
            ), "Bootstrap iteration dimension not found in x data."
            x, xerr = ci_from_bootstrap(x)
            y, yerr = ci_from_bootstrap(y)
            ax.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                **self._plot_kwargs(default_kwargs, **kwargs),
                capsize=0,
            )
        else:
            ax.plot(x, y, **self._plot_kwargs(default_kwargs, **kwargs))
        self._format_axis(ax)
        if draw_1to1_line:
            add_1to1_line(ax)

        if scatter:
            raise NotImplementedError("Scatter plotting not implemented yet.")

        return fig, ax

    def _plot_kwargs(self, defaults, **kwargs):
        return defaults | kwargs

    def _format_axis(self, ax):
        ax.format(
            tickminor=False,
            grid=False,
            xlabel=self.variable_for_conditioning,
            ylabel=self.variable_for_evaluation,
            aspect="equal",
        )

        # add x margin
        full_x_width = ax.get_xlim()[1] - ax.get_xlim()[0]
        xmargin = 0.02  # fraciton of full width
        ax.set_xlim(
            ax.get_xlim()[0] - full_x_width * xmargin,
            ax.get_xlim()[1] + full_x_width * xmargin,
        )

    def plot_global_means(
        self,
        *args,
        x=None,
        y=None,
        ax=None,
        draw_1to1_line=True,
        scatter=False,
        **kwargs,
    ):
        if ax is None:
            fig, ax = uplt.subplots()
        else:
            fig = ax.figure
        if (x is None) and (self.data_global_mean is not None):
            x = self.data_global_mean[self.variable_for_conditioning]
        if (y is None) and (self.data_global_mean is not None):
            y = self.data_global_mean[self.variable_for_evaluation]

        default_kwargs = {
            "linestyle": "--",
            "color": "k",
            "alpha": 0.8,
            "zorder": 0,
            "lw": 0.8,
        }
        ax.axvline(x, **self._plot_kwargs(default_kwargs, **kwargs))
        ax.axhline(y, **self._plot_kwargs(default_kwargs, **kwargs))
        if draw_1to1_line:
            add_1to1_line(ax)
        self._format_axis(ax)
        return fig, ax

    def plot_scatter_all(self, ax=None, **kwargs):
        if ax is None:
            fig, ax = uplt.subplots()
        else:
            fig = ax.figure

        if self.data is None:
            raise ValueError("No data available for scatter plot.")

        x = self.data[self.variable_for_conditioning]
        y = self.data[self.variable_for_evaluation]

        default_kwargs = {"alpha": 0.5, "marker": "o", "s": 10}
        ax.scatter(
            x,
            y,
            **self._plot_kwargs(default_kwargs, **kwargs),
        )
        # add_1to1_line(ax)
        self._format_axis(ax)
        return fig, ax

    def get_empirical_slope(self) -> xr.DataArray:
        if self.data is None:
            raise ValueError("No data available for slope computation.")
        x = self.data[self.variable_for_conditioning].squeeze()
        y = self.data[self.variable_for_evaluation].squeeze()
        slope = _slope(x, y, dim=self.case_dim)
        return slope

    def get_analytical_slope(self) -> Optional[float]:
        if self.data is None:
            raise ValueError("No data available for slope computation.")
        population_variable_for_conditioning = self.variable_for_conditioning.replace(
            "ens_", "model_"
        )
        if population_variable_for_conditioning not in self.data.data_vars:
            population_variable_for_conditioning = (
                self.variable_for_conditioning.replace("ens_", "true_")
            )

        assert (
            population_variable_for_conditioning in self.data.data_vars
        ), f"Population variable '{population_variable_for_conditioning}' not found in global mean data."

        fc_data = self.data[self.variable_for_conditioning].squeeze()
        population_data = self.data[population_variable_for_conditioning].squeeze()
        eps_data = fc_data - population_data

        rel_ratio = reliability_ratio(
            variance_signal=population_data.var(dim=self.case_dim, ddof=1),
            variance_noise=eps_data.var(dim=self.case_dim, ddof=1),
        )
        return rel_ratio

    def _var_eps(self):
        raise NotImplementedError("_subclass must implement _var_eps method.")

    def get_estimated_slope(self):
        var_eps_mean = self._var_eps().mean(dim=self.case_dim)
        var_total = self.data[self.variable_for_conditioning].var(
            dim=self.case_dim, ddof=1
        )
        var_signal = var_total - var_eps_mean
        reliability_ratio_value = reliability_ratio(var_signal, var_eps_mean)
        return reliability_ratio_value


class SpreadErrorEvaluation(SyntheticEvaluation):
    """Wrapper around spread_error_stats with binning and plotting support."""

    data: (
        xr.Dataset
        | xr.DataArray
        | SyntheticForecasts
        | Sequence[xr.Dataset | xr.DataArray | SyntheticForecasts]
        | Mapping[object, xr.Dataset | xr.DataArray | SyntheticForecasts]
    )
    variable_for_conditioning: str
    variable_for_evaluation: str
    ens_dim: str = "member"
    bins: Optional[int | Iterable[float]] = None
    data_global_mean: Optional[xr.Dataset] = None
    data_binned_mean: Optional[xr.Dataset] = None

    def __init__(
        self,
        data: xr.Dataset | xr.DataArray | xr.DataTree,
        *,
        variable_for_conditioning: str,
        variable_for_evaluation: str,
        ens_dim: str = "member",
        case_dim: str = "time",
        bins: Optional[int | Iterable[float]] = None,
    ):
        self.data = self.attach_spread_error_stats_to_data(data)
        super().__init__(
            data,
            variable_for_conditioning=variable_for_conditioning,
            variable_for_evaluation=variable_for_evaluation,
            ens_dim=ens_dim,
            case_dim=case_dim,
            bins=bins,
        )

        # self._spread_unbiased = spread_unbiased
        # self._error_unbiased = error_unbiased

    def attach_spread_error_stats_to_data(self, data):
        ens_mean = data["ens_mean"]
        obs = data["obs"]
        ens_size = data[self.ens_dim].size

        data["raw_squared_error"] = squared_error(
            ens_mean=ens_mean, obs=obs, n_member=ens_size, unbiased=False
        )
        data["unbiased_squared_error"] = squared_error(
            ens_mean=ens_mean, obs=obs, n_member=ens_size, unbiased=True
        )
        return data

    def _var_eps(self) -> xr.DataArray:
        """
        Distribution-free estimate of the finite-ensemble noise of the sample variance S^2.

        Implements:
            Var(S^2) = mu4/n - sigma^4 * (n-3)/(n*(n-1))

        where:
        - n is ensemble size
        - mu4 is the 4th central moment of the member distribution
        - sigma^2 is the member variance

        We estimate mu4 unbiasedly using k-statistics:
            mu4_hat = k4 + 3*k2^2
        with k2 = unbiased variance (ddof=1), k4 = unbiased 4th cumulant.

        Returns the case-mean of Var(S^2 | case).
        Requires n >= 4.
        """

        return sampling_variance_of_variance(
            self.data["forecast"], ens_dim=self.ens_dim
        )


class MeanMeanEvaluation(SyntheticEvaluation):
    """
    Compare ensemble mean to observed mean with optional binning and slope.
    """

    def _var_eps(self) -> xr.DataArray:
        return sampling_variance_of_mean(self.data["forecast"], ens_dim=self.ens_dim)


class ProbabilityFrequencyEvaluation(SyntheticEvaluation):
    """
    Evaluate event probability against observed frequency for a threshold.
    """

    def _plot_each_interval_separately(self, ds, plotting_function, **kwargs):
        if self.data_binned_mean is None:
            raise ValueError("Binned data not available for plotting.")

        intervals = ds["interval"]

        if intervals is not None:
            ds = ds.sel(interval=intervals)

        if "ax" in kwargs:
            ax = kwargs.pop("ax")
            if ax is None:
                fig = ax.figure
            else:
                fig = None
        else:
            fig, ax = None, None

        if ds["interval"].size == 1:
            ds = ds.squeeze("interval")
            # plot curve for only a single interval
            return plotting_function(
                x=ds[self.variable_for_conditioning],
                y=ds[self.variable_for_evaluation],
                ax=ax,
                **kwargs,
            )
        else:
            # plot multiple curves for multiple intervals
            for i, interval in enumerate(ds["interval"]):
                fig, ax = plotting_function(
                    x=ds[self.variable_for_conditioning].sel(interval=interval),
                    y=ds[self.variable_for_evaluation].sel(interval=interval),
                    ax=ax,
                    label=f"Interval {interval.values}",
                    color=f"C{i}",
                    **kwargs,
                )
            return fig, ax

    def plot_binned_means(
        self,
        **kwargs,
    ):
        return self._plot_each_interval_separately(
            self.data_binned_mean, super().plot_binned_means, **kwargs
        )

    def plot_global_means(
        self,
        **kwargs,
    ):
        return self._plot_each_interval_separately(
            self.data_global_mean, super().plot_global_means, **kwargs
        )

    def _var_eps(self) -> xr.DataArray:
        """
        Finite-ensemble noise variance of the per-case event probability estimate p_j.

        Binomial sampling: Var(p̂ | p) = p(1-p)/M, averaged over cases.
        """

        return sampling_variance_of_probability(
            self.data["ens_p_interval"], ens_size=self.data.sizes[self.ens_dim]
        )


def sampling_variance_of_variance(
    ensemble_data: xr.DataArray, ens_dim: str
) -> xr.DataArray:
    """
    Compute the sampling variance of the ensemble variance S^2 per case.

    Implements:
        Var(S^2) = mu4/n - sigma^4 * (n-3)/(n*(n-1))
    where:
    - n is ensemble size
    - mu4 is the 4th central moment of the member distribution
    - sigma^2 is the member variance
    Requires n >= 4.
    """

    x: xr.DataArray = ensemble_data
    md = ens_dim

    n = x.sizes[md]
    if n < 4:
        raise ValueError(
            "Need at least 4 ensemble members for k-statistics (mu4) estimation."
        )

    # Center members per case
    mu = x.mean(md)
    C = x - mu

    # Central moments with denominator n
    m2 = (C**2).mean(md)
    m4 = (C**4).mean(md)

    # k2: unbiased variance (equals sample variance with ddof=1)
    k2 = (n * m2) / (n - 1)

    # k4: unbiased 4th cumulant
    denom = (n - 1) * (n - 2) * (n - 3)
    k4 = (n**2 * ((n + 1) * m4 - 3.0 * (n - 1) * (m2**2))) / denom

    # unbiased 4th central moment
    mu4_hat = k4 + 3.0 * (k2**2)

    # Your formula
    var_s2 = (mu4_hat / n) - ((n - 3) / (n * (n - 1))) * (k2**2)

    # scale
    var_s2 = ((n - 1) / n) ** 2 * var_s2
    return var_s2


def sampling_variance_of_mean(
    ensemble_data: xr.DataArray, ens_dim: str
) -> xr.DataArray:
    """
    Compute the sampling variance of the ensemble mean per case.

    Var(ens_mean) = sigma^2 / n
    where:
    - n is ensemble size
    - sigma^2 is the member variance
    """

    x: xr.DataArray = ensemble_data
    ens_size = x.sizes[ens_dim]
    sigma2 = x.var(ens_dim, ddof=1)

    var_mean = sigma2 / ens_size
    return var_mean


def sampling_variance_of_probability(p: xr.DataArray, ens_size: int) -> xr.DataArray:
    """
    Compute the sampling variance of the ensemble probability per case.

    Var(ens_p) = p(1-p) / n
    where:
    - n is ensemble size
    - p is the event probability
    """

    var_p = p * (1.0 - p) / (ens_size - 1)
    return var_p
