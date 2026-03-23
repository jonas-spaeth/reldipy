import xarray as xr

from reldipy.utils import bin_by_quantiles, quantile_transform


def test_quantile_transform(forecasts):
    da = forecasts(n_cases=100, m=20, sigma=5.0)

    # probabilities for being above zero
    probs = (da > 0).mean(dim="number")

    # Rank according to case dimension: from lowest to highest probability
    qt_da = quantile_transform(probs, dim="case", method="average")

    # Basic sanity checks
    print(qt_da)
    assert isinstance(qt_da, xr.DataArray)
    assert qt_da.min().values >= 0.0
    assert qt_da.max().values <= 1.0


def test_bin_by_quantiles(forecasts):
    da = forecasts(n_cases=100, m=20, sigma=5.0)

    # Bin by quantiles of ensemble mean
    ens_mean = da.mean(dim="number")

    binned = bin_by_quantiles(
        dataset=ens_mean.to_dataset(name="forecast"),
        value_var="forecast",
        n_bins=5,
        along_dim="case",
    )

    # Compute mean within each bin
    binned_mean = binned.mean(dim="case")

    # Basic sanity checks
    print(binned_mean)
    assert isinstance(binned_mean, xr.Dataset)
    assert "forecast" in binned_mean
    assert "forecast_bins" in binned_mean.coords


def test_ci_from_bootstrap(forecasts):
    assert False
    # TODO: Implement test for ci_from_bootstrap
