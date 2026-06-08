import xarray as xr

from reldipy.verification import (
    EnsembleMeanDenoiser,
    EnsembleProbabilityDenoiser,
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


def test_ensemble_mean_denoiser_transfer(forecasts):
    import numpy as np

    m_fit = 10
    m_new = 50

    train = forecasts(n_cases=500, m=m_fit)

    denoiser = EnsembleMeanDenoiser(ens_dim="number")
    denoiser.fit(train, case_dim="case")

    transferred = denoiser.transfer(m_new)

    # Check that the transferred denoiser is fitted and has correct ensemble size
    assert transferred.is_fitted
    assert transferred.ens_size_current == m_new

    # Check that beta matches the analytic transfer formula
    beta_fit = denoiser.beta.item()
    ratio = m_fit / m_new
    beta_expected = beta_fit / (beta_fit + (1.0 - beta_fit) * ratio)
    assert np.isclose(transferred.beta.item(), beta_expected)

    # Larger ensemble -> less noise -> beta_new > beta_fit
    assert transferred.beta.item() > denoiser.beta.item()

    # Transferred denoiser can transform new data with m_new members
    test_new = forecasts(n_cases=50, m=m_new, seed=99)
    result = transferred.transform(test_new)
    assert isinstance(result, xr.DataArray)
    assert result.dims == ("case",)

    # Sanity: transferring back to the original size recovers the original beta
    recovered = transferred.transfer(m_fit)
    assert np.isclose(recovered.beta.item(), beta_fit, rtol=1e-6)
    # Shared attributes (clim_mean, samplevar) are preserved through round-trip
    assert np.isclose(recovered.clim_mean.item(), denoiser.clim_mean.item())
    assert np.isclose(recovered.samplevar.item(), denoiser.samplevar.item())

    # Noise variance scales correctly with ensemble size ratio
    assert np.isclose(transferred.noisevar.item(), denoiser.noisevar.item() * ratio)
    # Recovering back: noisevar should return to original
    assert np.isclose(recovered.noisevar.item(), denoiser.noisevar.item(), rtol=1e-6)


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


def test_ensemble_probability_denoiser_transfer(forecasts):
    import numpy as np

    m_fit = 10
    m_new = 50

    train = (forecasts(n_cases=500, m=m_fit) > 0).mean(dim="number")

    denoiser = EnsembleProbabilityDenoiser(ens_size=m_fit)
    denoiser.fit(train, case_dim="case")

    transferred = denoiser.transfer(m_new)

    # Check the transferred denoiser is fitted and has correct ensemble size
    assert transferred.is_fitted
    assert transferred.ens_size == m_new

    # Check that beta matches the analytic transfer formula
    beta_fit = denoiser.beta.item()
    ratio = (m_fit - 1) / (m_new - 1)
    beta_expected = beta_fit / (beta_fit + (1.0 - beta_fit) * ratio)
    assert np.isclose(transferred.beta.item(), beta_expected)

    # Larger ensemble -> less noise -> beta_new > beta_fit
    assert transferred.beta.item() > denoiser.beta.item()

    # Transferred denoiser can transform new data derived from m_new members
    test_new = (forecasts(n_cases=50, m=m_new, seed=99) > 0).mean(dim="number")
    result = transferred.transform(test_new)
    assert isinstance(result, xr.DataArray)
    assert result.dims == ("case",)
    assert ((result >= 0.0) & (result <= 1.0)).all().item()

    # Sanity: transferring back to the original size recovers the original beta
    recovered = transferred.transfer(m_fit)
    assert np.isclose(recovered.beta.item(), beta_fit, rtol=1e-6)
    # Shared attributes (clim_prob, samplevar) are preserved through round-trip
    assert np.isclose(recovered.clim_prob.item(), denoiser.clim_prob.item())
    assert np.isclose(recovered.samplevar.item(), denoiser.samplevar.item())

    # Noise variance scales correctly with ensemble size ratio
    assert np.isclose(transferred.noisevar.item(), denoiser.noisevar.item() * ratio)
    # Recovering back: noisevar should return to original
    assert np.isclose(recovered.noisevar.item(), denoiser.noisevar.item(), rtol=1e-6)
