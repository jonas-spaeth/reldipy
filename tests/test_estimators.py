import numpy as np
import pytest
import xarray as xr

from reldipy.estimators import _between_stats_block, xr_between_var_of_true_var


def test_between_stats_block_basic_and_no_clip():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    var_truevar, var_v, var_w, reliability_v, v, w = _between_stats_block(
        arr, assume_normal=True, clip_nonneg=False
    )

    np.testing.assert_allclose(v, np.array([0.5, 0.5]))
    np.testing.assert_allclose(w, np.array([0.5, 0.5]))
    np.testing.assert_allclose(var_v, 0.0)
    np.testing.assert_allclose(var_w, 0.5)
    assert var_truevar < 0  # no clipping applied
    assert np.isnan(reliability_v)  # denominator is zero so reliability is undefined


def test_between_stats_block_requires_case_and_member_dims():
    with pytest.raises(ValueError):
        _between_stats_block(np.array([1.0, 2.0]))


def test_xr_between_var_of_true_var_matches_block_output():
    data = xr.DataArray(
        [
            [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]],  # lead = 0
            [[1.0, 3.0, 5.0], [2.0, 2.0, 2.0]],  # lead = 1
        ],
        dims=("lead", "start_date", "number"),
        coords={
            "lead": [0, 1],
            "start_date": [0, 1],
            "number": [0, 1, 2],
        },
    )

    result = xr_between_var_of_true_var(
        data, case_dim="start_date", member_dim="number", assume_normal=True
    )
    expected = _between_stats_block(data.values, assume_normal=True, clip_nonneg=True)
    exp_var_truevar, exp_var_v, exp_var_w, exp_reliability, exp_v, exp_w = expected

    np.testing.assert_allclose(result["var_truevar"], exp_var_truevar)
    np.testing.assert_allclose(result["var_v"], exp_var_v)
    np.testing.assert_allclose(result["var_w"], exp_var_w)
    np.testing.assert_allclose(result["reliability_v"], exp_reliability)
    np.testing.assert_allclose(result["v"], exp_v)
    np.testing.assert_allclose(result["w"], exp_w)
    assert np.array_equal(result["v"]["start_date"], data["start_date"])


def test_xr_between_var_of_true_var_missing_dims_raises():
    data = xr.DataArray(
        [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], dims=("start_date", "member")
    )
    with pytest.raises(ValueError):
        xr_between_var_of_true_var(data, case_dim="start_date", member_dim="number")
