import numpy as np
import pytest
import xarray as xr


@pytest.fixture
def forecasts():
    def _make(n_cases=500, m=10, sigma=1.0, seed=42):
        rng = np.random.default_rng(seed)
        ens = rng.normal(0, sigma, size=(n_cases, m))

        cases = np.arange(n_cases)
        numbers = np.arange(m)

        da = xr.DataArray(
            ens,
            dims=["case", "number"],
            coords={"case": cases, "number": numbers},
        )
        return da

    return _make


@pytest.fixture
def obs():
    def _make(n_cases=500, mu=0.0, sigma=1.0, seed=24):
        rng = np.random.default_rng(seed)
        observations = rng.normal(mu, sigma, size=n_cases)

        cases = np.arange(n_cases)

        da = xr.DataArray(
            observations,
            dims=["case"],
            coords={"case": cases},
        )
        return da

    return _make
