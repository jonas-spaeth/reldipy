import numpy as np
import xarray as xr

import reldipy


def test_probability_intervals_include_population_and_empirical():
    n, m = 10, 20
    model = reldipy.SyntheticForecasts(
        n_timesteps=n,
        m_ensemble_members=m,
        true_variance=reldipy.sample_variance_series(n, style="small"),
        true_mean=reldipy.sample_mean_series(n, style="small"),
        distribution="normal",
        probability_intervals=[(-1.0, 0.0)],
    )
    ds = model.to_dataset(keep_members=True, random_seed=0)

    # Interval coords and variables exist
    assert "interval" in ds.coords
    assert "true_p_interval" in ds
    assert "ens_p_interval" in ds
    assert "obs_interval_indicator" in ds

    # Shapes: (interval, time)
    assert ds["true_p_interval"].shape == (1, n)
    assert ds["ens_p_interval"].shape == (1, n)
    assert ds["obs_interval_indicator"].shape == (1, n)

    # Empirical probabilities are between 0 and 1
    assert np.all(
        (ds["ens_p_interval"].values >= 0.0) & (ds["ens_p_interval"].values <= 1.0)
    )

    # Observation indicator is 0/1
    obs_vals = ds["obs_interval_indicator"].values
    assert set(np.unique(obs_vals)).issubset({0.0, 1.0})


def test_probability_frequency_evaluation_uses_interval_probs():
    n, m = 30, 12
    model = reldipy.SyntheticForecasts(
        n_timesteps=n,
        m_ensemble_members=m,
        true_variance=reldipy.sample_variance_series(n, style="medium"),
        true_mean=reldipy.sample_mean_series(n, style="medium"),
        distribution="normal",
        probability_intervals=[(-1.0, 0.0)],
    )
    ds = model.to_dataset(keep_members=True, random_seed=1)
    interval_key = ds["interval"].values[0]

    evaluator = reldipy.ProbabilityFrequencyEvaluation(
        ds, interval=interval_key, bins=3
    )
    res = evaluator.evaluate()

    assert "forecast_probability" in res
    assert "observed_frequency" in res
    assert "slope" in res
    assert "binned_forecast_probability" in res

    expected_prob = ds["ens_p_interval"].sel(interval=interval_key, drop=True)
    xr.testing.assert_allclose(res["forecast_probability"], expected_prob)
