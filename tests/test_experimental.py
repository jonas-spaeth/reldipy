import numpy as np
import xarray as xr

from reldipy.experimental import (
    between_case_components,
    conditional_binned_mean,
    linreg_via_covvar,
    per_case_member_variance,
    per_case_var_of_variance_unbiased,
    shrink_sigma2,
    spread_skill_conditional,
)


def test_per_case_variance_and_sampling_variance():
    da = xr.DataArray(
        [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]], dims=("time", "member")
    )
    var = per_case_member_variance(da, member_dim="member")
    np.testing.assert_allclose(var, np.array([5.0 / 3.0, 0.0]))

    w_normal = per_case_var_of_variance_unbiased(
        da, member_dim="member", assume_normal=True
    )
    expected_w = (2.0 / (da.sizes["member"] + 1)) * (var**2)
    np.testing.assert_allclose(w_normal, expected_w)

    # with assume_normal=False and sufficient members, the estimator falls back to the
    # unbiased computation (zero here because members are identical)
    da_non_normal = xr.DataArray([[1.0, 1.0, 1.0, 1.0]], dims=("time", "member"))
    w_non_normal = per_case_var_of_variance_unbiased(
        da_non_normal, member_dim="member", assume_normal=False
    )
    np.testing.assert_allclose(w_non_normal, 0.0)


def test_between_components_and_shrinkage():
    V = xr.DataArray([1.0, 3.0], dims="time")
    W = xr.DataArray([0.5, 0.5], dims="time")

    comps = between_case_components(V, W, time_dim="time", clip_nonneg=True)
    np.testing.assert_allclose(comps["var_v"], 2.0)
    np.testing.assert_allclose(comps["var_w"], 0.5)
    np.testing.assert_allclose(comps["var_truevar"], 1.5)
    np.testing.assert_allclose(comps["mu_v"], 2.0)
    np.testing.assert_allclose(comps["reliability_v"], 0.75)

    shrunk = shrink_sigma2(V, comps["mu_v"], comps["var_truevar"], comps["var_w"])
    np.testing.assert_allclose(shrunk, np.array([1.25, 2.75]))


def test_linreg_and_conditional_binning():
    x = xr.DataArray([1.0, 2.0, 3.0], dims="time")
    y = xr.DataArray([2.0, 4.0, 6.0], dims="time")
    reg = linreg_via_covvar(x, y, dim="time")

    assert int(reg["n"].item()) == 3
    np.testing.assert_allclose(reg["slope"], 2.0)
    np.testing.assert_allclose(reg["intercept"], 0.0)
    np.testing.assert_allclose(reg["R2"], 1.0)

    binned = conditional_binned_mean(x, y, nbins=2, time_dim="time")
    assert "x_bin" in binned and "y_bin" in binned
    assert binned["x_bin"].sizes["x_center"] == 2
    np.testing.assert_allclose(binned["x_bin"], np.array([1.5, 3.0]))
    np.testing.assert_allclose(binned["y_bin"], np.array([3.0, 6.0]))


def test_spread_skill_conditional_end_to_end():
    forecast = xr.DataArray(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 2.0, 2.0, 2.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dims=("time", "member"),
    )
    obs = xr.DataArray([3.0, 1.0, 0.0], dims="time")
    true_variance = xr.DataArray([1.0, 0.5, 0.25], dims="time")
    ds = xr.Dataset(dict(forecast=forecast, obs=obs, true_variance=true_variance))

    out = spread_skill_conditional(
        ds, time_dim="time", member_dim="member", nbins=2, assume_normal=True
    )

    expected_keys = {
        "v",
        "w",
        "sigma2_tilde",
        "se",
        "se_unbiased",
        "var_v",
        "var_w",
        "var_truevar",
        "mu_v",
        "reliability_v",
        "slope_corrected",
        "x_bin_corrected",
    }
    assert expected_keys.issubset(set(out.data_vars))
    np.testing.assert_allclose(out["se_unbiased"], np.array([0.2, 0.8, 0.2]))
    assert out["v"].sizes["time"] == 3
    assert np.all(out["reliability_v"].values >= 0)
