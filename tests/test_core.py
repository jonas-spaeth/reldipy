import numpy as np
import xarray as xr
import pytest

from reldipy.core import (
    create_sample_dataset,
    variance_equally_distributed,
    quantile_transform,
    bin_by_quantiles,
    spread_error_stats,
)


def test_create_sample_dataset_basic_and_keep_members():
    ds = create_sample_dataset(
        n_timesteps=4,
        m_ensemble_members=3,
        true_variance=1.0,
        random_seed=0,
        keep_members=False,
    )
    assert isinstance(ds, xr.Dataset)
    # expected variables
    for var in ("ens_mean", "ens_variance", "obs", "true_variance", "true_mean"):
        assert var in ds
    assert "model_variance" not in ds
    assert ds.dims["time"] == 4
    assert "forecast" not in ds

    # when keep_members True, `forecast` exists with correct shape
    ds2 = create_sample_dataset(
        n_timesteps=3,
        m_ensemble_members=4,
        true_variance=0.5,
        random_seed=1,
        keep_members=True,
    )
    assert "forecast" in ds2
    assert ds2["forecast"].shape == (3, 4)
    assert ds2["forecast"].dims == ("time", "member")


def test_create_sample_dataset_mean_shift_and_true_mean():
    ds = create_sample_dataset(
        n_timesteps=5,
        m_ensemble_members=2,
        true_variance=1.0,
        true_mean=("normal", 0.5),
        model_mean=0.2,
        model_variance=0.8,
        random_seed=2,
    )
    # mean shifts stored in `true_mean`
    assert "true_mean" in ds
    assert ds["true_mean"].sizes["time"] == 5
    assert "model_mean" in ds
    assert "model_variance" in ds


def test_variance_equally_distributed_and_assert():
    cats = [0.1, 0.2]
    out = variance_equally_distributed(4, cats)
    assert out.shape[0] == 4
    # should repeat categories equally
    assert np.allclose(out[:2], 0.1) and np.allclose(out[2:], 0.2)

    # non-divisible ntimesteps should raise AssertionError
    with pytest.raises(AssertionError):
        variance_equally_distributed(5, cats)


def test_quantile_transform_simple():
    data = xr.DataArray([[1, 2, 3], [2, 1, 3]], dims=("time", "member"))
    q = quantile_transform(data, dim="member", method="average")
    # expected quantiles along member axis
    np.testing.assert_allclose(q.values[0], np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(q.values[1], np.array([0.5, 0.0, 1.0]))


def test_bin_by_quantiles_groups_and_missing_var():
    values = np.array([0, 1, 2, 3])
    ds = xr.Dataset(
        {"value": ("time", values), "other": ("time", values * 10)},
        coords={"time": np.arange(4)},
    )
    grouped = bin_by_quantiles(ds, value_var="value", n_bins=2, along_dim="time")
    means = grouped.mean()
    # the binned result should have two bins for the binned dimension
    val = means["value"]
    # locate the bin-dimension (it ends with '_bins' when created by groupby_bins)
    bin_dim = [d for d in val.dims if d.endswith("_bins")]
    assert len(bin_dim) == 1
    assert val.sizes[bin_dim[0]] == 2

    # requesting a missing variable should raise KeyError
    ds2 = xr.Dataset({"a": ("time", [1, 2, 3])}, coords={"time": np.arange(3)})
    with pytest.raises(KeyError):
        bin_by_quantiles(ds2, value_var="value", n_bins=2, along_dim="time")


def test_spread_error_stats_basic_and_unbiased_corrections():
    # forecast with two ensemble members
    forecast = xr.DataArray([[1.0, 3.0], [2.0, 4.0]], dims=("time", "number"))
    analysis = xr.DataArray([2.0, 3.0], dims=("time",))
    ds = spread_error_stats(
        forecast, analysis, ens_dim="number", spread_unbiased=True, error_unbiased=True
    )

    # ensemble mean is [2.0, 3.0], variance with ddof=1 is 2.0 for both times
    np.testing.assert_allclose(ds["ens_variance"].values, np.array([2.0, 2.0]))
    # squared error between mean and analysis is zero (then scaled remains zero)
    np.testing.assert_allclose(ds["squared_error"].values, np.array([0.0, 0.0]))
    # ens_size stored as scalar
    assert int(ds["ens_size"].item()) == 2

    # Test with non-zero squared error and error_unbiased False/True
    analysis2 = xr.DataArray([1.0, 4.0], dims=("time",))
    ds_no_unbias = spread_error_stats(
        forecast,
        analysis2,
        ens_dim="number",
        spread_unbiased=False,
        error_unbiased=False,
    )
    # mean - analysis = [1.0, -1.0] -> squared = [1,1]
    np.testing.assert_allclose(
        ds_no_unbias["squared_error"].values, np.array([1.0, 1.0])
    )

    ds_unbias = spread_error_stats(
        forecast,
        analysis2,
        ens_dim="number",
        spread_unbiased=False,
        error_unbiased=True,
    )
    # when error_unbiased True the squared_error is multiplied by ens_size/(ens_size+1) = 2/3
    np.testing.assert_allclose(
        ds_unbias["squared_error"].values, np.array([2.0 / 3.0, 2.0 / 3.0])
    )

    # analysis with ensemble dim of size 1 should be squeezed
    analysis3 = xr.DataArray([[2.0], [3.0]], dims=("time", "number"))
    ds3 = spread_error_stats(
        forecast, analysis3, ens_dim="number", spread_unbiased=True, error_unbiased=True
    )
    np.testing.assert_allclose(ds3["squared_error"].values, np.array([0.0, 0.0]))
