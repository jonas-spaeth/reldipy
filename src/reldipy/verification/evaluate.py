from __future__ import annotations

import operator as op
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from mpl_toolkits.axes_grid1 import make_axes_locatable

from reldipy.utils import (
    ci_from_bootstrap,
    quantile_transform,
    resample_iterations,
    slope,
)

from .against_obs import brier_score, spread_error_stats
from .denoise import EnsembleMeanDenoiser, EnsembleProbabilityDenoiser
from .slopes import (
    ideal_slope_ensmean_obsmean,
    ideal_slope_ensprob_obsfreq,
    ideal_slope_ensvar_squerr,
    reliability_ratio,
    sampling_variance_of_mean,
    sampling_variance_of_probabilities,
    sampling_variance_of_variance,
)

BinSpec = int | Sequence[float] | str | None
CaseDim = str | Sequence[str]
_UNSET = object()

_EVENT_OPERATORS: dict[
    str, Callable[[xr.DataArray, xr.DataArray | float], xr.DataArray]
] = {
    ">": op.gt,
    ">=": op.ge,
    "<": op.lt,
    "<=": op.le,
}


def _identity_line(ax: plt.Axes) -> None:
    lower = min(ax.get_xlim()[0], ax.get_ylim()[0])
    upper = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lower, upper], [lower, upper], color="k", lw=0.8, zorder=0)


def _line_from_slope(
    x: xr.DataArray,
    slope_value: xr.DataArray,
    x_anchor: xr.DataArray,
    y_anchor: xr.DataArray,
) -> xr.DataArray:
    return y_anchor + slope_value * (x - x_anchor)


def _as_scalar_or_dataarray(value: float | xr.DataArray) -> float | xr.DataArray:
    if isinstance(value, xr.DataArray):
        return value
    return float(value)


def _normalize_bins_for_cache(bins: BinSpec) -> object:
    if bins is None or isinstance(bins, (int, str)):
        return bins
    return tuple(float(value) for value in bins)


def _normalize_case_dim(case_dim: CaseDim) -> str | tuple[str, ...]:
    if isinstance(case_dim, str):
        return case_dim
    return tuple(case_dim)


def _is_multi_case_dim(case_dim: str | tuple[str, ...]) -> bool:
    return isinstance(case_dim, tuple)


@dataclass(frozen=True)
class _ProbabilitySpec:
    threshold: float | None = None
    operator: str = ">"
    quantile: float | None = None


class _DenoiseAccessor:
    def __init__(self, parent: _BaseReliabilityEvaluator) -> None:
        self._parent = parent


class _MeanDenoiseAccessor(_DenoiseAccessor):
    @cached_property
    def _denoiser(self) -> EnsembleMeanDenoiser:
        denoiser = EnsembleMeanDenoiser(ens_dim=self._parent.owner.ens_dim)
        denoiser.fit(self._parent.owner.forecasts, case_dim=self._parent.owner.case_dim)
        return denoiser

    @property
    def beta(self) -> xr.DataArray:
        assert self._denoiser.beta is not None
        return self._denoiser.beta

    def transform(self, forecasts: xr.DataArray | None = None) -> xr.DataArray:
        data = self._parent.owner.forecasts if forecasts is None else forecasts
        return self._denoiser.transform(data)

    def expected_gain(
        self, ens_size_target: int | Sequence[int] | np.ndarray | None = None
    ) -> xr.DataArray:
        return self._denoiser.expected_mse_gain(ens_size_target=ens_size_target)

    def expected_relative_gain(
        self, ens_size_target: int | Sequence[int] | np.ndarray | None = None
    ) -> xr.DataArray:
        return self._denoiser.expected_relative_mse_gain(
            ens_size_target=ens_size_target
        )

    def effective_ens_size(self) -> xr.DataArray:
        return self._denoiser.eff_ens_size()


class _ProbabilityDenoiseAccessor(_DenoiseAccessor):
    @cached_property
    def _denoiser(self) -> EnsembleProbabilityDenoiser:
        denoiser = EnsembleProbabilityDenoiser(ens_size=self._parent.owner.ens_size)
        denoiser.fit(
            self._parent.forecast_statistic, case_dim=self._parent.owner.case_dim
        )
        return denoiser

    @property
    def beta(self) -> xr.DataArray:
        assert self._denoiser.beta is not None
        return self._denoiser.beta

    def transform(self, probabilities: xr.DataArray | None = None) -> xr.DataArray:
        data = (
            self._parent.forecast_statistic if probabilities is None else probabilities
        )
        return self._denoiser.transform(data)

    def expected_gain(
        self, ens_size_target: int | Sequence[int] | np.ndarray | None = None
    ) -> xr.DataArray:
        return self._denoiser.expected_brier_score_gain(ens_size_target=ens_size_target)

    def expected_relative_gain(
        self, ens_size_target: int | Sequence[int] | np.ndarray | None = None
    ) -> xr.DataArray:
        return self._denoiser.expected_relative_brier_score_gain(
            ens_size_target=ens_size_target
        )

    def effective_ens_size(self) -> xr.DataArray:
        return self._denoiser.eff_ens_size()


class _BaseReliabilityEvaluator:
    forecast_label = "Forecast statistic"
    observed_label = "Observed statistic"
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    xformatter = None
    yformatter = None

    def __init__(self, owner: ReliabilityEvaluation) -> None:
        self.owner = owner
        self._evaluation_cache: dict[object, xr.Dataset] = {}

    def _resolve_bins(self, bins: BinSpec | object) -> BinSpec:
        if bins is _UNSET:
            return self.owner.bins
        return bins  # type: ignore[return-value]

    def _resolve_iterations(self, iterations: int | None | object) -> int | None:
        if iterations is _UNSET:
            return self.owner.iterations
        return iterations  # type: ignore[return-value]

    def _spawn_with_owner(
        self, owner: ReliabilityEvaluation
    ) -> _BaseReliabilityEvaluator:
        raise NotImplementedError

    @property
    def forecast_statistic(self) -> xr.DataArray:
        raise NotImplementedError

    @property
    def observed_statistic(self) -> xr.DataArray:
        if self.owner.obs is None:
            raise ValueError("Observed data are required for this diagnostic.")
        raise NotImplementedError

    @cached_property
    def denoise(self) -> _DenoiseAccessor:
        raise NotImplementedError

    def _compute_noise_variance(self) -> xr.DataArray:
        raise NotImplementedError

    def _compute_expected_slope(self) -> xr.DataArray:
        raise NotImplementedError

    def _score_name(self) -> str | None:
        return None

    def _score(self) -> xr.DataArray | None:
        return None

    def _extra_result_fields(self) -> dict[str, xr.DataArray]:
        return {}

    def _plot_expected_anchor(self) -> tuple[xr.DataArray, xr.DataArray]:
        x_anchor = self.forecast_statistic.mean(self.owner.case_dim)
        return x_anchor, x_anchor

    def _compute_binned_summary(self, bins: BinSpec) -> xr.Dataset | None:
        if bins is None:
            return None

        dataset = xr.Dataset({"forecast_statistic": self.forecast_statistic})
        if self.owner.obs is not None:
            dataset["observed_statistic"] = self.observed_statistic

        reduce_dim: str | tuple[str, ...] = self.owner.case_dim
        if _is_multi_case_dim(self.owner.case_dim):
            stacked_case_dim = "__case_stack__"
            dataset = dataset.stack({stacked_case_dim: self.owner.case_dim})
            reduce_dim = stacked_case_dim

        group_dim: str
        if isinstance(bins, str) and bins == "unique":
            grouped = dataset.groupby("forecast_statistic")
            binned_mean = grouped.mean(reduce_dim)
            counts = grouped.count(reduce_dim)["forecast_statistic"]
            group_dim = "forecast_statistic"
            centers = binned_mean[group_dim]
        elif isinstance(bins, int):
            if _is_multi_case_dim(self.owner.case_dim):
                raise NotImplementedError(
                    "Quantile binning currently supports only a single case dimension. "
                    "Use explicit bin edges when case_dim has multiple dimensions."
                )
            ranked = quantile_transform(
                dataset["forecast_statistic"],
                dim=self.owner.case_dim,
                method="average",
            )
            grouped = dataset.groupby_bins(
                ranked,
                bins=np.linspace(0.0, 1.0, bins + 1),
                include_lowest=True,
            )
            binned_mean = grouped.mean(reduce_dim)
            counts = grouped.count(reduce_dim)["forecast_statistic"]
            group_dim = next(dim for dim in binned_mean.dims if dim.endswith("_bins"))
            centers = xr.DataArray(
                np.array(
                    [interval.mid for interval in binned_mean[group_dim].to_index()]
                ),
                dims=(group_dim,),
                coords={group_dim: binned_mean[group_dim]},
            )
        else:
            grouped = dataset.groupby_bins(
                dataset["forecast_statistic"],
                bins=np.asarray(bins, dtype=float),
                include_lowest=True,
            )
            binned_mean = grouped.mean(reduce_dim)
            counts = grouped.count(reduce_dim)["forecast_statistic"]
            group_dim = next(dim for dim in binned_mean.dims if dim.endswith("_bins"))
            centers = xr.DataArray(
                np.array(
                    [interval.mid for interval in binned_mean[group_dim].to_index()]
                ),
                dims=(group_dim,),
                coords={group_dim: binned_mean[group_dim]},
            )

        binned = xr.Dataset(
            {
                "binned_forecast_statistic": binned_mean["forecast_statistic"].rename(
                    {group_dim: "bin"}
                ),
                "binned_count": counts.rename({group_dim: "bin"}),
                "bin_center": centers.rename({group_dim: "bin"}),
                "count_plot_x": binned_mean["forecast_statistic"].rename(
                    {group_dim: "bin"}
                ),
            }
        )
        if "observed_statistic" in binned_mean:
            binned["binned_observed_statistic"] = binned_mean[
                "observed_statistic"
            ].rename({group_dim: "bin"})
        return binned

    def _evaluate_once(self, resolved_bins: BinSpec) -> xr.Dataset:
        case_dim = self.owner.case_dim
        forecast_stat = self.forecast_statistic
        noisevar = self._compute_noise_variance()
        samplevar = forecast_stat.var(case_dim, ddof=1)
        beta = reliability_ratio(noisevar=noisevar.mean(case_dim), samplevar=samplevar)

        result = xr.Dataset(
            {
                "forecast_statistic": forecast_stat,
                "noise_variance": noisevar,
                "mean_noise_variance": noisevar.mean(case_dim),
                "sample_variance": samplevar,
                "beta": beta,
                "expected_slope": self._compute_expected_slope(),
                "forecast_climatology": forecast_stat.mean(case_dim),
            }
        )
        extra_fields = self._extra_result_fields()
        for name, value in extra_fields.items():
            result[name] = value

        score_name = self._score_name()
        score = self._score()
        if self.owner.obs is not None:
            result["observed_statistic"] = self.observed_statistic
            empirical_slope = slope(
                forecast_stat, self.observed_statistic, dim=case_dim
            )
            empirical_intercept = self.observed_statistic.mean(
                case_dim
            ) - empirical_slope * forecast_stat.mean(case_dim)
            result["empirical_slope"] = empirical_slope
            result["empirical_intercept"] = empirical_intercept
            result["observed_climatology"] = self.observed_statistic.mean(case_dim)
        if score_name is not None and score is not None:
            result[score_name] = score

        binned = self._compute_binned_summary(resolved_bins)
        if binned is not None:
            result = xr.merge([result, binned])

        return result

    def evaluate(
        self,
        *,
        bins: BinSpec | object = _UNSET,
        iterations: int | None | object = _UNSET,
    ) -> xr.Dataset:
        resolved_bins = self._resolve_bins(bins)
        resolved_iterations = self._resolve_iterations(iterations)
        cache_key = (_normalize_bins_for_cache(resolved_bins), resolved_iterations)
        if cache_key in self._evaluation_cache:
            return self._evaluation_cache[cache_key]

        if resolved_iterations is None:
            result = self._evaluate_once(resolved_bins)
            self._evaluation_cache[cache_key] = result
            return result

        if resolved_iterations < 1:
            raise ValueError("iterations must be >= 1.")

        resampled_forecasts, resampled_obs, resampled_case_dim = (
            self.owner._resample_inputs(resolved_iterations)
        )
        iteration_results: list[xr.Dataset] = []
        for iteration in range(resampled_forecasts.sizes["iteration"]):
            iter_owner = self.owner._spawn(
                forecasts=resampled_forecasts.isel(iteration=iteration, drop=True),
                obs=(
                    resampled_obs.isel(iteration=iteration, drop=True)
                    if resampled_obs is not None
                    else None
                ),
                case_dim=resampled_case_dim,
            )
            iter_evaluator = self._spawn_with_owner(iter_owner)
            iteration_results.append(iter_evaluator._evaluate_once(resolved_bins))

        result = xr.concat(
            iteration_results,
            dim=xr.IndexVariable("iteration", np.arange(len(iteration_results))),
        )

        self._evaluation_cache[cache_key] = result
        return result

    def plot(
        self,
        ax: plt.Axes | None = None,
        *,
        bins: BinSpec | object = _UNSET,
        iterations: int | None | object = _UNSET,
        show_empirical: bool = True,
        show_expected: bool = True,
        show_counts: bool = True,
        show_climatology: bool = True,
    ) -> tuple[plt.Figure, plt.Axes]:
        if self.owner.obs is None:
            raise ValueError(
                "Observed data are required for plotting reliability diagrams."
            )

        result = self.evaluate(bins=bins, iterations=iterations)
        raw_result = (
            result.isel(iteration=0, drop=True)
            if "iteration" in result.dims
            else result
        )
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        _identity_line(ax)
        marker_facecolor = ax.get_facecolor()

        if (
            "binned_forecast_statistic" in raw_result
            and "binned_observed_statistic" in raw_result
        ):
            if "iteration" in result.dims:
                x_raw, x_lower, x_upper = ci_from_bootstrap(
                    result["binned_forecast_statistic"]
                )
                y_raw, y_lower, y_upper = ci_from_bootstrap(
                    result["binned_observed_statistic"]
                )
                x = np.asarray(x_raw)
                y = np.asarray(y_raw)
                xerr = np.vstack(
                    [
                        np.abs(x - np.asarray(x_lower).squeeze()),
                        np.abs(np.asarray(x_upper).squeeze() - x),
                    ]
                )
                yerr = np.vstack(
                    [
                        np.abs(y - np.asarray(y_lower).squeeze()),
                        np.abs(np.asarray(y_upper).squeeze() - y),
                    ]
                )
                ax.errorbar(
                    x,
                    y,
                    xerr=xerr,
                    yerr=yerr,
                    marker="o",
                    markersize=6,
                    lw=0.8,
                    markerfacecolor=marker_facecolor,
                    markeredgecolor="0.45",
                    color="0.45",
                    markeredgewidth=0.8,
                    linestyle="-",
                    capsize=0,
                    zorder=20,
                    label="Binned means",
                )
            else:
                ax.plot(
                    raw_result["binned_forecast_statistic"],
                    raw_result["binned_observed_statistic"],
                    marker="o",
                    markersize=6,
                    lw=0.8,
                    markerfacecolor=marker_facecolor,
                    markeredgecolor="0.45",
                    color="0.45",
                    markeredgewidth=0.8,
                    zorder=20,
                    label="Binned means",
                )
        else:
            ax.scatter(
                raw_result["forecast_statistic"],
                raw_result["observed_statistic"],
                s=12,
                alpha=0.35,
                color="0.45",
                label="Cases",
                zorder=5,
            )

        x_min = (
            self.xlim[0]
            if self.xlim is not None
            else float(raw_result["forecast_statistic"].min())
        )
        x_max = (
            self.xlim[1]
            if self.xlim is not None
            else float(raw_result["forecast_statistic"].max())
        )
        x_values = xr.DataArray(np.linspace(x_min, x_max, 200), dims=("plot_x",))

        if show_empirical and "empirical_slope" in raw_result:
            y_empirical = _line_from_slope(
                x_values,
                raw_result["empirical_slope"],
                raw_result["forecast_climatology"],
                raw_result["observed_climatology"],
            )
            ax.plot(
                x_values,
                y_empirical,
                color="C0",
                lw=2,
                label="Empirical slope",
                zorder=11,
            )

        if show_expected:
            x_anchor, y_anchor = self._plot_expected_anchor()
            y_expected = _line_from_slope(
                x_values,
                raw_result["expected_slope"],
                x_anchor,
                y_anchor,
            )
            ax.plot(
                x_values,
                y_expected,
                color="C2",
                lw=3,
                linestyle=":",
                label="Perfect-Reliability\nBenchmark",
                zorder=12,
            )

        if show_climatology:
            ax.axvline(
                float(raw_result["forecast_climatology"]),
                linestyle="--",
                color="k",
                alpha=0.8,
                zorder=1,
                lw=0.8,
            )
            ax.axhline(
                float(raw_result["observed_climatology"]),
                linestyle="--",
                color="k",
                alpha=0.8,
                zorder=1,
                lw=0.8,
            )

        if show_counts and "binned_count" in raw_result:
            if hasattr(ax, "panel"):
                ax_panel = ax.panel(side="top", width=0.2)
            else:
                divider = make_axes_locatable(ax)
                ax_panel = divider.append_axes("top", size="20%", pad=0.05, sharex=ax)
            count_plot_x = np.asarray(raw_result["count_plot_x"].values, dtype=float)
            count_values = np.asarray(raw_result["binned_count"].values, dtype=float)
            max_count = float(np.nanmax(count_values)) if count_values.size else 0.0
            if max_count > 0.0:
                normalized_counts = count_values / max_count
            else:
                normalized_counts = count_values
            if count_plot_x.size > 1:
                # xlim span divided by number of points with some padding factor
                xmin, xmax = ax.get_xlim()
                bar_width = (xmax - xmin) / count_plot_x.size # * 0.8
            else:
                bar_width = 0.5

            ax_panel.bar(
                count_plot_x,
                normalized_counts,
                color="0.35",
                width=bar_width,
            )
            ax_panel.set_ylim(0.0, 1.0)
            if hasattr(ax_panel, "format"):
                ax_panel.format(ylabel="", yticks=[], grid=False, ylabelpad=0.3)
                if hasattr(ax_panel, "tick_params"):
                    ax_panel.tick_params(axis="x", labelbottom=False)
            else:
                ax_panel.tick_params(axis="x", labelbottom=False)
                ax_panel.set_yticks([])
                ax_panel.grid(False)
                ax_panel.spines["right"].set_visible(False)
                ax_panel.spines["top"].set_visible(False)

        ax.set_xlabel(self.forecast_label)
        ax.set_ylabel(self.observed_label)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)
        ax.minorticks_off()
        if self.xlim is not None:
            ax.set_xlim(*self.xlim)
        if self.ylim is not None:
            ax.set_ylim(*self.ylim)
        if self.xformatter is not None:
            ax.xaxis.set_major_formatter(self.xformatter)
        if self.yformatter is not None:
            ax.yaxis.set_major_formatter(self.yformatter)
        return fig, ax


class _EnsembleMeanEvaluator(_BaseReliabilityEvaluator):
    forecast_label = "Ensemble mean"
    observed_label = "Observation"

    @property
    def forecast_statistic(self) -> xr.DataArray:
        return self.owner.forecasts.mean(self.owner.ens_dim)

    @property
    def observed_statistic(self) -> xr.DataArray:
        if self.owner.obs is None:
            raise ValueError(
                "Observed data are required for mean-vs-observation diagnostics."
            )
        return self.owner.obs

    @cached_property
    def denoise(self) -> _MeanDenoiseAccessor:
        return _MeanDenoiseAccessor(self)

    def _spawn_with_owner(
        self, owner: ReliabilityEvaluation
    ) -> _BaseReliabilityEvaluator:
        return owner.ensmean

    def _compute_noise_variance(self) -> xr.DataArray:
        return sampling_variance_of_mean(
            self.owner.forecasts, ens_dim=self.owner.ens_dim
        )

    def _compute_expected_slope(self) -> xr.DataArray:
        return ideal_slope_ensmean_obsmean(
            self.owner.forecasts,
            ens_dim=self.owner.ens_dim,
            case_dim=self.owner.case_dim,
        )


class _EnsembleVarianceEvaluator(_BaseReliabilityEvaluator):
    forecast_label = "Ensemble variance"
    observed_label = r"$\frac{m}{m+1} \times$ squared error"

    @cached_property
    def _spread_error(self) -> xr.Dataset:
        if self.owner.obs is None:
            raise ValueError("Observed data are required for spread-error diagnostics.")
        return spread_error_stats(
            forecast=self.owner.forecasts,
            analysis=self.owner.obs,
            ens_dim=self.owner.ens_dim,
        )

    @property
    def forecast_statistic(self) -> xr.DataArray:
        return self.owner.forecasts.var(self.owner.ens_dim, ddof=1)

    @property
    def observed_statistic(self) -> xr.DataArray:
        return self._spread_error["squared_error"]

    def _extra_result_fields(self) -> dict[str, xr.DataArray]:
        return {
            "adjusted_squared_error": self._spread_error["squared_error"],
            "raw_squared_error": self._spread_error["squared_error"]
            * ((self.owner.ens_size + 1) / self.owner.ens_size),
        }

    @cached_property
    def denoise(self) -> _DenoiseAccessor:
        raise AttributeError(
            "Variance denoising is not exposed via the object API yet."
        )

    def _spawn_with_owner(
        self, owner: ReliabilityEvaluation
    ) -> _BaseReliabilityEvaluator:
        return owner.ensvar

    def _compute_noise_variance(self) -> xr.DataArray:
        return sampling_variance_of_variance(
            self.owner.forecasts,
            ens_dim=self.owner.ens_dim,
        )

    def _compute_expected_slope(self) -> xr.DataArray:
        return ideal_slope_ensvar_squerr(
            self.owner.forecasts,
            ens_dim=self.owner.ens_dim,
            case_dim=self.owner.case_dim,
        )


class _ProbabilityEvaluator(_BaseReliabilityEvaluator):
    forecast_label = "Forecast probability"
    observed_label = "Observation frequency"
    xlim = (0.0, 1.0)
    ylim = (0.0, 1.0)
    xformatter = plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    yformatter = plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0)

    def __init__(self, owner: ReliabilityEvaluation, spec: _ProbabilitySpec) -> None:
        super().__init__(owner)
        self.spec = spec

    @cached_property
    def threshold(self) -> float | xr.DataArray:
        if self.spec.threshold is not None and self.spec.quantile is not None:
            raise ValueError("Specify either threshold or quantile, not both.")
        if self.spec.threshold is None and self.spec.quantile is None:
            raise ValueError("Probability evaluation requires threshold or quantile.")
        if self.spec.operator not in _EVENT_OPERATORS:
            raise ValueError(f"Unsupported operator: {self.spec.operator}")

        if self.spec.threshold is not None:
            return _as_scalar_or_dataarray(self.spec.threshold)

        assert self.spec.quantile is not None
        if not 0.0 <= self.spec.quantile <= 1.0:
            raise ValueError("quantile must be in [0, 1].")

        if _is_multi_case_dim(self.owner.case_dim):
            raise NotImplementedError(
                "Quantile-based probability events currently support only a single case dimension."
            )

        reduce_dims = [self.owner.case_dim, self.owner.ens_dim]
        return self.owner.forecasts.quantile(self.spec.quantile, dim=reduce_dims)

    def _event_mask(self, data: xr.DataArray) -> xr.DataArray:
        event_operator = _EVENT_OPERATORS[self.spec.operator]
        return event_operator(data, self.threshold)

    @property
    def forecast_statistic(self) -> xr.DataArray:
        return self._event_mask(self.owner.forecasts).mean(self.owner.ens_dim)

    @property
    def observed_statistic(self) -> xr.DataArray:
        if self.owner.obs is None:
            raise ValueError("Observed data are required for probability diagnostics.")
        return self._event_mask(self.owner.obs).astype(float)

    @cached_property
    def denoise(self) -> _ProbabilityDenoiseAccessor:
        return _ProbabilityDenoiseAccessor(self)

    def _spawn_with_owner(
        self, owner: ReliabilityEvaluation
    ) -> _BaseReliabilityEvaluator:
        return owner.ensprob(
            threshold=self.spec.threshold,
            operator=self.spec.operator,
            quantile=self.spec.quantile,
        )

    def _compute_noise_variance(self) -> xr.DataArray:
        return sampling_variance_of_probabilities(
            self.forecast_statistic, self.owner.ens_size
        )

    def _compute_expected_slope(self) -> xr.DataArray:
        return ideal_slope_ensprob_obsfreq(
            probabilities=self.forecast_statistic,
            ens_size=self.owner.ens_size,
            case_dim=self.owner.case_dim,
        )

    def _score_name(self) -> str | None:
        return "mean_brier_score" if self.owner.obs is not None else None

    def _score(self) -> xr.DataArray | None:
        if self.owner.obs is None:
            return None
        return brier_score(
            self.forecast_statistic,
            self.observed_statistic,
            case_dim=self.owner.case_dim,
        )


class ReliabilityEvaluation:
    """Convenience entry point for reliability diagnostics and denoising helpers."""

    def __init__(
        self,
        forecasts: xr.DataArray,
        obs: xr.DataArray | None = None,
        *,
        ens_dim: str = "number",
        case_dim: CaseDim = "start_date",
        bins: BinSpec = None,
        iterations: int | None = None,
    ) -> None:
        normalized_case_dim = _normalize_case_dim(case_dim)
        if ens_dim not in forecasts.dims:
            raise ValueError(f"Ensemble dimension '{ens_dim}' not found in forecasts.")
        missing_forecast_dims = [
            dim
            for dim in np.atleast_1d(normalized_case_dim)
            if dim not in forecasts.dims
        ]
        if missing_forecast_dims:
            raise ValueError(
                f"Case dimension(s) {missing_forecast_dims!r} not found in forecasts."
            )
        if obs is not None:
            missing_obs_dims = [
                dim for dim in np.atleast_1d(normalized_case_dim) if dim not in obs.dims
            ]
            if missing_obs_dims:
                raise ValueError(
                    f"Case dimension(s) {missing_obs_dims!r} not found in observations."
                )
        if iterations is not None and iterations < 1:
            raise ValueError("iterations must be >= 1.")

        self.forecasts = forecasts
        self.obs = obs
        self.ens_dim = ens_dim
        self.case_dim = normalized_case_dim
        self.bins = bins
        self.iterations = iterations
        self.ens_size = forecasts.sizes[ens_dim]
        self._probability_cache: dict[_ProbabilitySpec, _ProbabilityEvaluator] = {}

    def _spawn(
        self,
        *,
        forecasts: xr.DataArray,
        obs: xr.DataArray | None,
        case_dim: CaseDim | None = None,
    ) -> ReliabilityEvaluation:
        return type(self)(
            forecasts,
            obs,
            ens_dim=self.ens_dim,
            case_dim=self.case_dim if case_dim is None else case_dim,
            bins=self.bins,
            iterations=self.iterations,
        )

    def _resample_inputs(
        self, iterations: int
    ) -> tuple[xr.DataArray, xr.DataArray | None, str | tuple[str, ...]]:
        dataset = xr.Dataset({"forecasts": self.forecasts})
        if self.obs is not None:
            dataset["obs"] = self.obs

        resample_dim: str | tuple[str, ...] = self.case_dim
        resampled_case_dim: str | tuple[str, ...] = self.case_dim
        if _is_multi_case_dim(self.case_dim):
            resample_dim = "__case_stack__"
            resampled_case_dim = resample_dim
            dataset = dataset.stack({resample_dim: self.case_dim})

        resampled = resample_iterations(
            dataset, iterations=iterations, dim=resample_dim
        )
        forecasts = resampled["forecasts"]
        obs = resampled["obs"] if "obs" in resampled else None
        return forecasts, obs, resampled_case_dim

    @cached_property
    def ensmean(self) -> _EnsembleMeanEvaluator:
        return _EnsembleMeanEvaluator(self)

    @cached_property
    def ensvar(self) -> _EnsembleVarianceEvaluator:
        return _EnsembleVarianceEvaluator(self)

    def ensprob(
        self,
        *,
        threshold: float | None = None,
        operator: str = ">",
        quantile: float | None = None,
    ) -> _ProbabilityEvaluator:
        spec = _ProbabilitySpec(
            threshold=threshold, operator=operator, quantile=quantile
        )
        evaluator = self._probability_cache.get(spec)
        if evaluator is None:
            evaluator = _ProbabilityEvaluator(self, spec)
            self._probability_cache[spec] = evaluator
        return evaluator
