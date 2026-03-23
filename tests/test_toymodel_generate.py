import numpy as np
import xarray as xr

from reldipy.toymodel import (
    SyntheticForecasts,
    sample_mean_series,
    sample_variance_series,
    variance_equally_distributed,
)


def test_SyntheticForecasts_normal():

    ### Test Case 1: Normal distribution with specified means and variances

    nt = 100
    true_mean = np.zeros(nt)
    model_mean = np.zeros(nt) + 0.1
    true_variance = np.linspace(1.0, 4.0, nt)
    model_variance = np.linspace(1.5, 3.5, nt)

    toymodel = SyntheticForecasts(
        n_timesteps=nt,
        m_ensemble_members=10,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution="normal",
        probability_intervals=[(-np.inf, 0.0), (0.0, np.inf)],
    )

    ds = toymodel.to_dataset()

    print(list(ds.data_vars))

    assert all(
        key in ds
        for key in [
            "forecast",
            "obs",
            "ens_mean",
            "true_mean",
            "ens_variance",
            "true_variance",
            "ens_p_interval",
            "true_p_interval",
            "obs_interval_indicator",
            "model_variance",
            "model_mean",
        ]
    )
    assert isinstance(ds, xr.Dataset)
    np.testing.assert_array_equal(ds["true_mean"].values, true_mean)
    np.testing.assert_array_equal(ds["model_mean"].values, model_mean)
    np.testing.assert_array_equal(ds["true_variance"].values, true_variance)
    np.testing.assert_array_equal(ds["model_variance"].values, model_variance)


def test_SyntheticForecasts_skewnormal():
    ### Test Case 2: Skewnormal distribution
    nt = 50
    true_variance = np.linspace(2.0, 5.0, nt)
    model_variance = np.linspace(1.0, 4.0, nt)
    true_mean = np.linspace(-1.0, 1.0, nt)
    model_mean = np.linspace(-0.5, 1.5, nt)

    toymodel2 = SyntheticForecasts(
        n_timesteps=50,
        m_ensemble_members=20,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution="skewnormal",
        probability_intervals=[(-np.inf, 0.0), (0.0, np.inf)],
    )

    ds2 = toymodel2.to_dataset()

    print(list(ds2.data_vars))
    assert all(
        key in ds2
        for key in [
            "forecast",
            "obs",
            "ens_mean",
            "true_mean",
            "ens_variance",
            "true_variance",
            "ens_p_interval",
            "true_p_interval",
            "obs_interval_indicator",
            "model_variance",
            "model_mean",
        ]
    )
    assert isinstance(ds2, xr.Dataset)


def test_SyntheticForecasts_reproducibility():
    ### Test Case 3: Test reproducability with fixed random seed
    nt = 20
    true_variance = np.linspace(1.0, 2.0, nt)
    model_variance = np.linspace(1.0, 2.0, nt)
    true_mean = np.zeros(nt)
    model_mean = np.zeros(nt) + 0.1

    toymodel3a = SyntheticForecasts(
        n_timesteps=20,
        m_ensemble_members=5,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution="normal",
    )
    toymodel3b = SyntheticForecasts(
        n_timesteps=20,
        m_ensemble_members=5,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution="normal",
    )
    ds3a = toymodel3a.to_dataset(random_seed=12345)
    ds3b = toymodel3b.to_dataset(random_seed=12345)
    ds3c = toymodel3b.to_dataset(random_seed=123456)

    np.testing.assert_array_equal(ds3a["forecast"].values, ds3b["forecast"].values)
    np.testing.assert_array_equal(ds3a["obs"].values, ds3b["obs"].values)
    np.testing.assert_raises(
        AssertionError,
        np.testing.assert_array_equal,
        ds3a["forecast"].values,
        ds3c["forecast"].values,
    )


def test_sample_mean_series():
    ### Test with provided styles
    nt = 100
    means_small = sample_mean_series(
        n_timesteps=nt,
        style="small",
    )
    means_large = sample_mean_series(
        n_timesteps=nt,
        style="large",
    )
    assert np.var(means_small) < np.var(means_large)

    ### Test with custom parameters
    means_custom = sample_mean_series(
        n_timesteps=nt,
        loc=1,
        scale=0.2,
    )
    np.testing.assert_almost_equal(np.mean(means_custom), 1, decimal=1)
    np.testing.assert_almost_equal(np.std(means_custom), 0.2, decimal=1)

    ### Test reproducibility
    means_a = sample_mean_series(
        n_timesteps=nt,
        loc=0,
        scale=1,
        random_seed=42,
    )
    means_b = sample_mean_series(
        n_timesteps=nt,
        loc=0,
        scale=1,
        random_seed=42,
    )
    np.testing.assert_array_equal(means_a, means_b)


def test_sample_variance_series():
    ### Test with provided styles
    nt = 100
    vars_small = sample_variance_series(
        n_timesteps=nt,
        style="small",
    )
    vars_large = sample_variance_series(
        n_timesteps=nt,
        style="large",
    )
    assert np.var(vars_small) < np.var(vars_large)
    assert np.all(vars_small >= 0)
    assert np.all(vars_large >= 0)

    ### Test reproducibility (via random seed)
    vars_a = sample_variance_series(
        n_timesteps=nt,
        distribution="chisquare",
        df=10,
        random_seed=24,
    )
    vars_b = sample_variance_series(
        n_timesteps=nt,
        distribution="chisquare",
        df=10,
        random_seed=24,
    )
    np.testing.assert_array_equal(vars_a, vars_b)

    ### Test reproducibility (via rng state)
    vars_a = sample_variance_series(
        n_timesteps=nt,
        distribution="chisquare",
        df=10,
        rng=np.random.default_rng(24),
    )
    vars_b = sample_variance_series(
        n_timesteps=nt,
        distribution="chisquare",
        df=10,
        rng=np.random.default_rng(24),
    )
    np.testing.assert_array_equal(vars_a, vars_b)


def test_variance_equally_distributed():
    nt = 50
    cats = [10, 20, 30, 40, 50]
    n_cats = len(cats)

    variances = variance_equally_distributed(
        ntimesteps=nt,
        categories=cats,
    )

    nt_per_cat = nt // n_cats

    for i in range(n_cats):
        from_idx = int(i * nt_per_cat)
        to_idx = int((i + 1) * nt_per_cat)
        expected_var = cats[i]

        np.testing.assert_array_equal(
            variances[from_idx:to_idx], np.full(nt_per_cat, expected_var)
        )
