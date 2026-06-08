import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
import pytest

from reldipy.verification import (
    EnsembleMeanDenoiser,
    EnsembleProbabilityDenoiser,
    ReliabilityEvaluation,
    ideal_slope_ensmean_obsmean,
    ideal_slope_ensprob_obsfreq,
    ideal_slope_ensvar_squerr,
    spread_error_stats,
)


def test_ideal_slope_ensmean_obsmean(forecasts):
    da = forecasts(n_cases=200, m=10, sigma=1.0)

    forecasts = da

    slope = ideal_slope_ensmean_obsmean(
        forecasts=forecasts,
        ens_dim="number",
        case_dim="case",
    )

    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0
    assert slope.values > 0


def test_ideal_slope_ensvar_squerr(forecasts):
    da = forecasts(n_cases=200, m=10, sigma=1.0)

    forecasts = da

    slope = ideal_slope_ensvar_squerr(
        forecasts=forecasts,
        ens_dim="number",
        case_dim="case",
    )

    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0
    assert slope.values > 0


def test_ideal_slope_ensprob_obsfreq(forecasts):
    da = forecasts(n_cases=200, m=10)
    probs = (da > 0).mean(dim="number")

    slope = ideal_slope_ensprob_obsfreq(
        probabilities=probs,
        ens_size=da.sizes["number"],
        case_dim="case",
    )

    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0
    assert 0 <= slope.values <= 1


def test_ideal_slope_helpers_support_tuple_case_dim():
    rng = np.random.default_rng(0)
    forecasts = xr.DataArray(
        rng.normal(size=(8, 3, 10)),
        dims=["case", "lead", "number"],
        coords={"case": np.arange(8), "lead": np.arange(3), "number": np.arange(10)},
    )

    slope_mean = ideal_slope_ensmean_obsmean(
        forecasts=forecasts,
        ens_dim="number",
        case_dim=("case", "lead"),
    )
    slope_var = ideal_slope_ensvar_squerr(
        forecasts=forecasts,
        ens_dim="number",
        case_dim=("case", "lead"),
    )
    slope_prob = ideal_slope_ensprob_obsfreq(
        probabilities=(forecasts > 0).mean(dim="number"),
        ens_size=forecasts.sizes["number"],
        case_dim=("case", "lead"),
    )

    assert slope_mean.ndim == 0
    assert slope_var.ndim == 0
    assert slope_prob.ndim == 0
    assert float(slope_mean) > 0.0
    assert np.isfinite(float(slope_var))
    assert np.isfinite(float(slope_prob))


def test_spread_error_stats(forecasts, obs):
    da_forecasts = forecasts(n_cases=200, m=10)
    da_obs = obs(n_cases=200)

    stats = spread_error_stats(
        forecast=da_forecasts,
        analysis=da_obs,
        ens_dim="number",
        spread_unbiased=True,
        error_unbiased=True,
    )

    print(stats)
    assert "ens_variance" in stats
    assert "squared_error" in stats


def test_ensemble_mean_denoiser_fit_and_transform(forecasts):
    train = forecasts(n_cases=200, m=10)
    test = forecasts(n_cases=50, m=10)

    denoiser = EnsembleMeanDenoiser(ens_dim="number")
    denoiser.fit(train, case_dim="case")
    transformed = denoiser.transform(test)
    gain = denoiser.expected_mse_gain()
    relative_gain = denoiser.expected_relative_mse_gain()

    assert isinstance(transformed, xr.DataArray)
    assert transformed.dims == ("case",)
    assert denoiser.beta is not None
    assert denoiser.beta.ndim == 0
    assert denoiser.noisevar is not None
    assert isinstance(gain, xr.DataArray)
    assert gain.ndim == 0
    assert isinstance(relative_gain, xr.DataArray)
    assert relative_gain.ndim == 0


def test_ensemble_probability_denoiser_fit_transform_and_expected_skill(forecasts):
    train = (forecasts(n_cases=200, m=10) > 0).mean(dim="number")
    test = (forecasts(n_cases=50, m=10) > 0).mean(dim="number")

    denoiser = EnsembleProbabilityDenoiser(ens_size=10)
    denoiser.fit(train, case_dim="case")
    transformed = denoiser.transform(test)
    gain = denoiser.expected_brier_score_gain()
    relative_gain = denoiser.expected_relative_brier_score_gain()

    assert isinstance(transformed, xr.DataArray)
    assert transformed.dims == ("case",)
    assert denoiser.beta is not None
    assert denoiser.beta.ndim == 0
    assert denoiser.noisevar is not None
    assert isinstance(gain, xr.DataArray)
    assert gain.ndim == 0
    assert isinstance(relative_gain, xr.DataArray)
    assert relative_gain.ndim == 0
    assert ((transformed >= 0.0) & (transformed <= 1.0)).all().item()


def test_reliability_evaluation_ensmean_with_obs_and_plot(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=100, m=10),
        obs(n_cases=100),
        ens_dim="number",
        case_dim="case",
        bins=5,
    )

    result = evaluation.ensmean.evaluate()
    fig, ax = plt.subplots()
    returned_fig, returned_ax = evaluation.ensmean.plot(ax=ax)

    assert "forecast_statistic" in result
    assert "observed_statistic" in result
    assert "expected_slope" in result
    assert "binned_count" in result
    assert "count_plot_x" in result
    assert "empirical_slope" in result
    xr.testing.assert_allclose(result["count_plot_x"], result["binned_forecast_statistic"])
    assert returned_fig is fig
    assert returned_ax is ax
    assert len(fig.axes) == 2
    assert len(ax.lines) >= 4
    count_ax = next(candidate for candidate in fig.axes if candidate is not ax)
    assert count_ax.get_ylim()[0] == 0.0
    assert count_ax.get_ylim()[1] == 1.0
    assert max(patch.get_height() for patch in count_ax.patches) == pytest.approx(1.0)
    plt.close(fig)


def test_reliability_evaluation_forecast_only_and_mean_denoise(forecasts):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=100, m=10),
        ens_dim="number",
        case_dim="case",
    )

    result = evaluation.ensmean.evaluate()
    denoised = evaluation.ensmean.denoise.transform()
    gain = evaluation.ensmean.denoise.expected_gain()

    assert "observed_statistic" not in result
    assert "expected_slope" in result
    assert denoised.dims == ("case",)
    assert gain.ndim == 0
    with pytest.raises(ValueError):
        evaluation.ensmean.plot()


def test_reliability_evaluation_probability_threshold_and_quantile(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=120, m=10),
        obs(n_cases=120),
        ens_dim="number",
        case_dim="case",
        bins=4,
    )

    threshold_eval = evaluation.ensprob(threshold=0.0, operator=">")
    same_threshold_eval = evaluation.ensprob(threshold=0.0, operator=">")
    quantile_eval = evaluation.ensprob(quantile=0.7, operator=">")

    threshold_result = threshold_eval.evaluate()
    quantile_result = quantile_eval.evaluate()
    denoised = threshold_eval.denoise.transform()

    assert threshold_eval is same_threshold_eval
    assert "mean_brier_score" in threshold_result
    assert "binned_count" in threshold_result
    assert "expected_slope" in quantile_result
    assert ((denoised >= 0.0) & (denoised <= 1.0)).all().item()


def test_reliability_evaluation_allows_per_evaluator_bins_override(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=120, m=10),
        obs(n_cases=120),
        ens_dim="number",
        case_dim="case",
    )

    mean_result = evaluation.ensmean.evaluate(bins=5)
    var_result = evaluation.ensvar.evaluate(bins=np.linspace(0.0, 3.0, 7))
    prob_result = evaluation.ensprob(threshold=0.0, operator=">").evaluate(
        bins=np.linspace(0.0, 1.0, 6)
    )
    default_result = evaluation.ensmean.evaluate()

    assert "binned_count" in mean_result
    assert "binned_count" in var_result
    assert "binned_count" in prob_result
    assert "binned_count" not in default_result


def test_reliability_evaluation_variance_uses_adjusted_squared_error(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=100, m=10),
        obs(n_cases=100),
        ens_dim="number",
        case_dim="case",
        bins=5,
    )

    result = evaluation.ensvar.evaluate()

    assert "adjusted_squared_error" in result
    assert "raw_squared_error" in result
    xr.testing.assert_allclose(
        result["observed_statistic"], result["adjusted_squared_error"]
    )
    xr.testing.assert_allclose(
        result["adjusted_squared_error"],
        result["raw_squared_error"] * (evaluation.ens_size / (evaluation.ens_size + 1)),
    )


def test_reliability_evaluation_supports_tuple_case_dim_for_reduction_paths():
    rng = np.random.default_rng(1)
    forecasts = xr.DataArray(
        rng.normal(size=(6, 4, 10)),
        dims=["case", "lead", "number"],
        coords={"case": np.arange(6), "lead": np.arange(4), "number": np.arange(10)},
    )
    obs = xr.DataArray(
        rng.normal(size=(6, 4)),
        dims=["case", "lead"],
        coords={"case": np.arange(6), "lead": np.arange(4)},
    )

    evaluation = ReliabilityEvaluation(
        forecasts,
        obs,
        ens_dim="number",
        case_dim=("case", "lead"),
        bins=np.linspace(-1.5, 1.5, 6),
    )

    mean_result = evaluation.ensmean.evaluate()
    var_result = evaluation.ensvar.evaluate()
    prob_result = evaluation.ensprob(threshold=0.0, operator=">").evaluate(
        bins=np.linspace(0.0, 1.0, 6)
    )

    assert mean_result["expected_slope"].ndim == 0
    assert var_result["expected_slope"].ndim == 0
    assert prob_result["expected_slope"].ndim == 0
    assert "binned_count" in mean_result
    assert "binned_count" in var_result
    assert "binned_count" in prob_result


def test_reliability_evaluation_rejects_quantile_binning_for_tuple_case_dim():
    rng = np.random.default_rng(2)
    forecasts = xr.DataArray(
        rng.normal(size=(6, 4, 10)),
        dims=["case", "lead", "number"],
    )

    evaluation = ReliabilityEvaluation(
        forecasts,
        ens_dim="number",
        case_dim=("case", "lead"),
    )

    with pytest.raises(NotImplementedError):
        evaluation.ensmean.evaluate(bins=5)

    with pytest.raises(NotImplementedError):
        evaluation.ensprob(quantile=0.7, operator=">").evaluate()


def test_reliability_evaluation_supports_bootstrap_iterations(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=120, m=10),
        obs(n_cases=120),
        ens_dim="number",
        case_dim="case",
        bins=5,
    )

    result = evaluation.ensmean.evaluate(iterations=5)

    assert "iteration" in result.dims
    assert result.sizes["iteration"] == 6
    assert "binned_forecast_statistic" in result
    assert "binned_observed_statistic" in result
    assert result["binned_forecast_statistic"].dims[0] == "iteration"


def test_reliability_evaluation_plot_supports_bootstrap_intervals(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=120, m=10),
        obs(n_cases=120),
        ens_dim="number",
        case_dim="case",
        bins=5,
    )

    fig, ax = plt.subplots()
    returned_fig, returned_ax = evaluation.ensmean.plot(ax=ax, iterations=5)

    assert returned_fig is fig
    assert returned_ax is ax
    assert len(fig.axes) == 2
    plt.close(fig)


def test_reliability_evaluation_constructor_iterations_default(forecasts, obs):
    evaluation = ReliabilityEvaluation(
        forecasts(n_cases=120, m=10),
        obs(n_cases=120),
        ens_dim="number",
        case_dim="case",
        bins=5,
        iterations=5,
    )

    result = evaluation.ensmean.evaluate()
    fig, ax = plt.subplots()
    returned_fig, returned_ax = evaluation.ensmean.plot(ax=ax)

    assert "iteration" in result.dims
    assert result.sizes["iteration"] == 6
    assert returned_fig is fig
    assert returned_ax is ax
    plt.close(fig)
