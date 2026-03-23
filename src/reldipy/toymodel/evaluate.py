from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import ultraplot as uplt
import xarray as xr

from reldipy.plotting import add_1to1_line
from reldipy.utils import ci_from_bootstrap, quantile_transform, slope
from reldipy.verification import (
    reliability_ratio,
    sampling_variance_of_mean,
    sampling_variance_of_probabilities,
    sampling_variance_of_variance,
    squared_error,
)

from .generate import SyntheticForecasts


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
    bins: int | Iterable[float] | None = None
    data_global_mean: xr.Dataset | None = None
    data_binned_mean: xr.Dataset | None = None
    data_binned_count: xr.Dataset | None = None

    def __init__(
        self,
        data: xr.Dataset | xr.DataArray | xr.DataTree,
        *,
        variable_for_conditioning: str,
        variable_for_evaluation: str,
        ens_dim: str = "member",
        case_dim: str = "time",
        bins: int | Iterable[float] | None = None,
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
                    dim=self.case_dim, fill_value=np.nan, **(aggregation_kws or {})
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
        sl = slope(x, y, dim=self.case_dim)
        return sl

    def get_analytical_slope(self) -> float | None:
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
            popvar=population_data.var(dim=self.case_dim, ddof=1),
            noisevar=eps_data.var(dim=self.case_dim, ddof=1),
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
        reliability_ratio_value = reliability_ratio(
            popvar=var_signal, noisevar=var_eps_mean
        )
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
    bins: int | Iterable[float] | None = None
    data_global_mean: xr.Dataset | None = None
    data_binned_mean: xr.Dataset | None = None

    def __init__(
        self,
        data: xr.Dataset | xr.DataArray | xr.DataTree,
        *,
        variable_for_conditioning: str,
        variable_for_evaluation: str,
        ens_dim: str = "member",
        case_dim: str = "time",
        bins: int | Iterable[float] | None = None,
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
            ens_mean=ens_mean, obs=obs, ens_size=ens_size, unbiased=False
        )
        data["unbiased_squared_error"] = squared_error(
            ens_mean=ens_mean, obs=obs, ens_size=ens_size, unbiased=True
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

        return sampling_variance_of_probabilities(
            self.data["ens_p_interval"], ens_size=self.data.sizes[self.ens_dim]
        )
