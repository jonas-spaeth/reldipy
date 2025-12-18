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

    true_mean = source.get("true_mean")
    true_variance = source.get("true_variance")
    if true_mean is not None:
        target["true_mean"] = true_mean
        if ens_mean is not None:
            target["eps_mean"] = ens_mean - true_mean
    if true_variance is not None and ens_variance is not None:
        target["true_variance"] = true_variance
        eps = ens_variance - true_variance
        target["eps_variance"] = eps
        var_signal = true_variance.var(dim="time", ddof=1)
        var_noise = eps.var(dim="time", ddof=1)
        target["reliability_ratio"] = reliability_ratio(var_signal, var_noise)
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


@dataclass
class SyntheticEvaluation:
    """
    Base class for evaluations that operate on synthetic forecasts or plain
    xarray datasets containing ``forecast`` and ``obs`` variables.
    Supports single or multiple datasets.
    """

    data: (
        xr.Dataset
        | xr.DataArray
        | SyntheticForecasts
        | Sequence[xr.Dataset | xr.DataArray | SyntheticForecasts]
        | Mapping[object, xr.Dataset | xr.DataArray | SyntheticForecasts]
    )
    ens_dim: str = "member"
    bins: Optional[int | Iterable[float]] = None
    by_variable: Optional[str] = None
    slope_from_bins: bool = False

    def __post_init__(self):
        if isinstance(self.data, Mapping) and not isinstance(self.data, xr.Dataset):
            self._labels = [str(k) for k in self.data.keys()]
            self._items = [_unwrap_dataset(v) for v in self.data.values()]
        elif isinstance(self.data, (list, tuple)):
            self._items = [_unwrap_dataset(d) for d in self.data]
            self._labels = [f"dataset {i+1}" for i in range(len(self._items))]
        else:
            self._items = [_unwrap_dataset(self.data)]
            self._labels = ["dataset 1"]

    def _get_forecast(self, obj) -> xr.DataArray:
        if isinstance(obj, xr.DataArray):
            return obj
        if "forecast" not in obj:
            raise ValueError("Dataset must include a 'forecast' variable.")
        return obj["forecast"]

    def _get_analysis(self, obj) -> xr.DataArray:
        if isinstance(obj, xr.DataArray):
            raise ValueError("Analysis variable not provided for DataArray input.")
        if "obs" in obj:
            return obj["obs"]
        raise ValueError("Dataset must include an 'obs' variable for analysis.")

    def evaluate(self) -> xr.Dataset:
        raise NotImplementedError

    def plot(self, *args, **kwargs):
        raise NotImplementedError

    def _resolve_x(self, ds: xr.Dataset, candidates: list[str]) -> xr.DataArray:
        for name in candidates:
            if name and name in ds:
                return ds[name]
        raise ValueError(f"None of the candidate x variables found: {candidates}")

    def _plot_common(
        self,
        datasets: list[xr.Dataset],
        *,
        x_candidates: list[str],
        y_key: str,
        xlabel: str,
        ylabel: str,
        title: str,
        plot_multiple: str,
        ax=None,
        add_slope_to_label: bool = False,
        labels: Optional[Iterable[str]] = None,
        plot_kws: Optional[dict] = None,
        legend_kws: Optional[dict] = None,
        scatter: bool = False,
        scatter_kws: Optional[dict] = None,
        fig_kws: Optional[dict] = None,
    ):
        if plot_multiple not in {"hue", "column"}:
            raise ValueError("plot_multiple must be 'hue' or 'column'")
        label_list = list(labels) if labels is not None else None
        plot_kws = plot_kws or {}
        legend_kws = legend_kws or {}
        scatter_kws = scatter_kws or dict(alpha=0.1, s=8, color="0.3")
        default_fig_kws = (
            {"refwidth": 2.2, "refheight": 2.2}
            if uplt is not None
            else {"figsize": (5, 4)}
        )
        fig_kws = {**default_fig_kws, **(fig_kws or {})}

        axes_list = _axis_factory(plot_multiple, len(datasets), ax, fig_kws)

        if plot_multiple == "hue":
            target_ax = axes_list[0]
            for idx, ds in enumerate(datasets):
                x_raw = self._resolve_x(ds, x_candidates)
                y_raw = ds[y_key]
                x_binned_key, y_binned_key = _binned_keys(ds, x_candidates, y_key)
                label = (
                    label_list[idx] if label_list else ds.attrs.get("label", "dataset")
                )
                if add_slope_to_label and "slope" in ds:
                    label = f"{label} (slope={float(ds['slope']):.2f})"
                _plot_series(
                    target_ax,
                    ds,
                    x_raw=x_raw,
                    y_raw=y_raw,
                    label=label,
                    plot_kws=plot_kws,
                    scatter=scatter,
                    scatter_kws=scatter_kws,
                    x_binned_key=x_binned_key,
                    y_binned_key=y_binned_key,
                )
            if hasattr(target_ax, "format"):
                target_ax.format(xlabel=xlabel, ylabel=ylabel, title=title)
                self._format_axis(target_ax)
            else:
                target_ax.set_xlabel(xlabel)
                target_ax.set_ylabel(ylabel)
                target_ax.set_title(title)
            target_ax.legend(**legend_kws)
            return axes_list

        for idx, (ds, axis) in enumerate(zip(datasets, axes_list)):
            x_raw = self._resolve_x(ds, x_candidates)
            y_raw = ds[y_key]
            x_binned_key, y_binned_key = _binned_keys(ds, x_candidates, y_key)
            label = label_list[idx] if label_list else ds.attrs.get("label", "dataset")
            if add_slope_to_label and "slope" in ds:
                label = f"{label} (slope={float(ds['slope']):.2f})"
            _plot_series(
                axis,
                ds,
                x_raw=x_raw,
                y_raw=y_raw,
                label=label,
                plot_kws=plot_kws,
                scatter=scatter,
                scatter_kws=scatter_kws,
                x_binned_key=x_binned_key,
                y_binned_key=y_binned_key,
            )
            if hasattr(axis, "format"):
                axis.format(xlabel=xlabel, ylabel=ylabel, title=label)
                self._format_axis(axis)
            else:
                axis.set_xlabel(xlabel)
                axis.set_ylabel(ylabel)
                axis.set_title(label)
        return axes_list

    @staticmethod
    def _format_axis(ax):
        ax.format(tickminor=False, grid=False)

        # add x margin
        full_x_width = ax.get_xlim()[1] - ax.get_xlim()[0]
        xmargin = 0.05  # fraciton of full width
        ax.set_xlim(
            ax.get_xlim()[0] - full_x_width * xmargin,
            ax.get_xlim()[1] + full_x_width * xmargin,
        )


class SpreadErrorEvaluation(SyntheticEvaluation):
    """Wrapper around spread_error_stats with binning and plotting support."""

    def __init__(
        self,
        data: (
            xr.Dataset
            | xr.DataArray
            | SyntheticForecasts
            | Sequence[xr.Dataset | xr.DataArray | SyntheticForecasts]
        ),
        *,
        ens_dim: str = "member",
        spread_unbiased: bool = True,
        error_unbiased: bool = True,
        bins: Optional[int | Iterable[float]] = None,
        by_variable: Optional[str] = None,
        slope_from_bins: bool = False,
    ) -> None:
        super().__init__(
            data=data,
            ens_dim=ens_dim,
            bins=bins,
            by_variable=by_variable,
            slope_from_bins=slope_from_bins,
        )
        self._spread_unbiased = spread_unbiased
        self._error_unbiased = error_unbiased

    def evaluate(self) -> xr.Dataset | list[xr.Dataset]:
        results = []
        for obj, label in zip(self._items, self._labels):
            forecast = self._get_forecast(obj)
            analysis = self._get_analysis(obj)
            stats = spread_error_stats(
                forecast,
                analysis,
                ens_dim=self.ens_dim,
                spread_unbiased=self._spread_unbiased,
                error_unbiased=self._error_unbiased,
            )
            stats["ens_mean"] = forecast.mean(self.ens_dim)
            stats = _attach_population_diagnostics(
                stats,
                obj,
                ens_mean=stats["ens_mean"],
                ens_variance=stats["ens_variance"],
            )

            x = (
                stats[self.by_variable]
                if self.by_variable and self.by_variable in stats
                else stats["ens_variance"]
            )
            y = stats["squared_error"]

            if self.bins is not None:
                binned, bin_dim = _bin_xy(
                    stats, bins=self.bins, dim="time", bin_source=x
                )
                for name, var in binned.data_vars.items():
                    stats[f"binned_{name}"] = var
                slope_x, slope_y, slope_dim = (
                    (binned["ens_variance"], binned["squared_error"], bin_dim)
                    if self.slope_from_bins
                    else (x, y, "time")
                )
            else:
                slope_x, slope_y, slope_dim = x, y, "time"

            stats["slope"] = _slope(slope_x, slope_y, slope_dim)
            stats.attrs["label"] = label
            results.append(stats)
        return results[0] if len(results) == 1 else results

    def plot(
        self,
        plot_multiple: str = "hue",
        ax=None,
        add_slope_to_label: bool = False,
        labels: Optional[Iterable[str]] = None,
        plot_kws: Optional[dict] = None,
        legend_kws: Optional[dict] = None,
        scatter: bool = False,
        scatter_kws: Optional[dict] = None,
        fig_kws: Optional[dict] = None,
    ):
        res = self.evaluate()
        datasets = res if isinstance(res, list) else [res]
        xlabel = self.by_variable or "Ens. variance\n(unbiased w.r.t. ens. size)"
        return self._plot_common(
            datasets,
            x_candidates=[self.by_variable, "ens_variance"],
            y_key="squared_error",
            xlabel=xlabel,
            ylabel="Squared error\n(unbiased w.r.t. ens. size)",
            title="Spread vs. Error",
            plot_multiple=plot_multiple,
            ax=ax,
            add_slope_to_label=add_slope_to_label,
            labels=labels,
            plot_kws=plot_kws,
            legend_kws=legend_kws,
            scatter=scatter,
            scatter_kws=scatter_kws,
            fig_kws=fig_kws,
        )


class MeanMeanEvaluation(SyntheticEvaluation):
    """
    Compare ensemble mean to observed mean with optional binning and slope.
    """

    def __init__(
        self,
        data: (
            xr.Dataset
            | xr.DataArray
            | SyntheticForecasts
            | Sequence[xr.Dataset | xr.DataArray | SyntheticForecasts]
        ),
        *,
        ens_dim: str = "member",
        bins: Optional[int | Iterable[float]] = None,
        by_variable: Optional[str] = None,
        slope_from_bins: bool = False,
    ) -> None:
        super().__init__(
            data=data,
            ens_dim=ens_dim,
            bins=bins,
            by_variable=by_variable,
            slope_from_bins=slope_from_bins,
        )

    def evaluate(self) -> xr.Dataset | list[xr.Dataset]:
        results = []
        for obj, label in zip(self._items, self._labels):
            fc = self._get_forecast(obj)
            obs = self._get_analysis(obj)
            fc_mean = fc.mean(self.ens_dim)

            bias = fc_mean - obs
            mae = np.abs(bias)
            ds = xr.Dataset(
                dict(
                    forecast_mean=fc_mean,
                    obs=obs,
                    bias=bias,
                    mae=mae,
                )
            )

            ens_var_source = (
                fc.var(self.ens_dim, ddof=1) if isinstance(fc, xr.DataArray) else None
            )
            ds = _attach_population_diagnostics(
                ds,
                obj,
                ens_mean=fc_mean,
                ens_variance=ens_var_source,
            )

            x = (
                ds[self.by_variable]
                if self.by_variable and self.by_variable in ds
                else fc_mean
            )
            y = obs
            if self.bins is not None:
                binned, bin_dim = _bin_xy(ds, bins=self.bins, dim="time", bin_source=x)
                for name, var in binned.data_vars.items():
                    ds[f"binned_{name}"] = var
                slope_x, slope_y, slope_dim = (
                    (binned["forecast_mean"], binned["obs"], bin_dim)
                    if self.slope_from_bins
                    else (x, y, "time")
                )
            else:
                slope_x, slope_y, slope_dim = x, y, "time"
            ds["slope"] = _slope(slope_x, slope_y, slope_dim)
            ds.attrs["label"] = label
            results.append(ds)
        return results[0] if len(results) == 1 else results

    def plot(
        self,
        plot_multiple: str = "hue",
        ax=None,
        add_slope_to_label: bool = False,
        labels: Optional[Iterable[str]] = None,
        plot_kws: Optional[dict] = None,
        legend_kws: Optional[dict] = None,
        scatter: bool = False,
        scatter_kws: Optional[dict] = None,
        fig_kws: Optional[dict] = None,
    ):
        res = self.evaluate()
        datasets = res if isinstance(res, list) else [res]
        xlabel = self.by_variable or "Ens. mean"
        return self._plot_common(
            datasets,
            x_candidates=[self.by_variable, "forecast_mean"],
            y_key="obs",
            xlabel=xlabel,
            ylabel="Mean of observations",
            title="Predicted vs. Observed Mean",
            plot_multiple=plot_multiple,
            ax=ax,
            add_slope_to_label=add_slope_to_label,
            labels=labels,
            plot_kws=plot_kws,
            legend_kws=legend_kws,
            scatter=scatter,
            scatter_kws=scatter_kws,
            fig_kws=fig_kws,
        )


class ProbabilityFrequencyEvaluation(SyntheticEvaluation):
    """
    Evaluate event probability against observed frequency for a threshold.
    """

    def __init__(
        self,
        data: (
            xr.Dataset
            | xr.DataArray
            | SyntheticForecasts
            | Sequence[xr.Dataset | xr.DataArray | SyntheticForecasts]
        ),
        *,
        threshold: Optional[float] = None,
        interval: Optional[object] = None,
        ens_dim: str = "member",
        bins: Optional[int | Iterable[float]] = None,
        by_variable: Optional[str] = "ens_p_interval",
        slope_from_bins: bool = False,
    ) -> None:
        super().__init__(
            data=data,
            ens_dim=ens_dim,
            bins=bins,
            by_variable=by_variable,
            slope_from_bins=slope_from_bins,
        )
        self._threshold = threshold
        self._interval = interval

    def evaluate(self) -> xr.Dataset | list[xr.Dataset]:
        results = []
        for obj, label in zip(self._items, self._labels):
            sel_interval = self._interval
            prob_source = None
            if (
                self.by_variable
                and isinstance(obj, xr.Dataset)
                and self.by_variable in obj
            ):
                prob_source = obj[self.by_variable]
            elif "ens_p_interval" in obj:
                prob_source = obj["ens_p_interval"]
            elif "ens_p_exceedance" in obj and "threshold" in obj.coords:
                prob_source = obj["ens_p_exceedance"].sel(
                    threshold=self._threshold, drop=True
                )

            if prob_source is not None and "interval" in prob_source.dims:
                if sel_interval is None:
                    sel_interval = prob_source["interval"].values[0]
                prob = prob_source.sel(interval=sel_interval, drop=True)
            elif prob_source is not None:
                prob = prob_source
            else:
                if self._threshold is None:
                    raise ValueError(
                        "Provide `interval` or `threshold` to compute forecast probability."
                    )
                fc = self._get_forecast(obj)
                prob = (fc >= self._threshold).astype(float).mean(self.ens_dim)

            if "obs_interval_indicator" in obj:
                obs_event = obj["obs_interval_indicator"]
                if "interval" in obs_event.dims:
                    if sel_interval is None:
                        sel_interval = obs_event["interval"].values[0]
                    obs_event = obs_event.sel(interval=sel_interval, drop=True)
            elif "obs_exceedance" in obj and "threshold" in obj.coords:
                obs_event = obj["obs_exceedance"].sel(
                    threshold=self._threshold, drop=True
                )
            else:
                obs = self._get_analysis(obj)
                if self._threshold is None:
                    raise ValueError(
                        "Cannot compute observed event without `threshold` or interval indicator."
                    )
                obs_event = (obs >= self._threshold).astype(float)

            ds = xr.Dataset(
                dict(
                    forecast_probability=prob,
                    observed_frequency=obs_event,
                    reliability_gap=prob.mean() - obs_event.mean(),
                )
            )
            if self.by_variable:
                if self.by_variable in obj and "interval" in obj[self.by_variable].dims:
                    ds[self.by_variable] = obj[self.by_variable].sel(
                        interval=sel_interval, drop=True
                    )
                else:
                    ds[self.by_variable] = prob

            if "true_p_interval" in obj:
                true_prob = obj["true_p_interval"]
                if "interval" in true_prob.dims:
                    if sel_interval is None:
                        sel_interval = true_prob["interval"].values[0]
                    ds["true_probability"] = true_prob.sel(
                        interval=sel_interval, drop=True
                    )

            x = (
                ds[self.by_variable]
                if self.by_variable and self.by_variable in ds
                else prob
            )
            y = obs_event
            ds = _attach_population_diagnostics(ds, obj)

            if self.bins is not None:
                binned, bin_dim = _bin_xy(ds, bins=self.bins, dim="time", bin_source=x)
                for name, var in binned.data_vars.items():
                    ds[f"binned_{name}"] = var
                slope_x, slope_y, slope_dim = (
                    (
                        binned["forecast_probability"],
                        binned["observed_frequency"],
                        bin_dim,
                    )
                    if self.slope_from_bins
                    else (x, y, "time")
                )
            else:
                slope_x, slope_y, slope_dim = x, y, "time"
            ds["slope"] = _slope(slope_x, slope_y, slope_dim)
            ds.attrs["label"] = label
            if sel_interval is not None:
                ds.attrs["interval"] = str(sel_interval)
            results.append(ds)
        return results[0] if len(results) == 1 else results

    def plot(
        self,
        plot_multiple: str = "hue",
        ax=None,
        add_slope_to_label: bool = False,
        labels: Optional[Iterable[str]] = None,
        plot_kws: Optional[dict] = None,
        legend_kws: Optional[dict] = None,
        scatter: bool = False,
        scatter_kws: Optional[dict] = None,
        fig_kws: Optional[dict] = None,
    ):
        res = self.evaluate()
        datasets = res if isinstance(res, list) else [res]
        xlabel = self.by_variable or "Forecast probability"
        return self._plot_common(
            datasets,
            x_candidates=[self.by_variable, "forecast_probability"],
            y_key="observed_frequency",
            xlabel=xlabel,
            ylabel="Observed frequency",
            title="Forecast vs. Observed Probability",
            plot_multiple=plot_multiple,
            ax=ax,
            add_slope_to_label=add_slope_to_label,
            labels=labels,
            plot_kws=plot_kws,
            legend_kws=legend_kws,
            scatter=scatter,
            scatter_kws=scatter_kws,
            fig_kws=fig_kws,
        )
