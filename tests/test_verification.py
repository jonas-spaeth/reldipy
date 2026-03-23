import xarray as xr

from reldipy.verification import (
    ideal_slope_ensmean_obsmean,
    ideal_slope_ensprob_obsfreq,
    ideal_slope_ensvar_squerr,
    spread_error_stats,
)


def test_ideal_slope_ensmean_obsmean(forecasts):
    da = forecasts(n_cases=200, m=10, sigma=1.0)

    # Use the ensemble forecasts
    forecasts = da

    slope = ideal_slope_ensmean_obsmean(
        forecasts=forecasts,
        ens_dim="number",
        case_dim="case",
    )

    # Basic sanity checks
    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0  # scalar
    assert slope.values > 0


def test_ideal_slope_ensvar_squerr(forecasts):
    da = forecasts(n_cases=200, m=10, sigma=1.0)

    # Use the ensemble forecasts
    forecasts = da

    slope = ideal_slope_ensvar_squerr(
        forecasts=forecasts,
        ens_dim="number",
        case_dim="case",
    )

    # Basic sanity checks
    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0  # scalar
    assert slope.values > 0


def test_ideal_slope_ensprob_obsfreq(forecasts):

    # Generate ensemble forecasts and convert to probabilities
    da = forecasts(n_cases=200, m=10)

    probs = (da > 0).mean(dim="number")

    # Compute ideal slope
    slope = ideal_slope_ensprob_obsfreq(
        probabilities=probs,
        ens_size=da.sizes["number"],
        case_dim="case",
    )

    # Basic sanity checks
    print(slope)
    assert isinstance(slope, xr.DataArray)
    assert slope.ndim == 0  # scalar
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

    # Basic sanity checks
    print(stats)
    assert "ens_variance" in stats
    assert "squared_error" in stats
