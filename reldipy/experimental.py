import numpy as np
import xarray as xr
from reldipy.core import bin_by_quantiles
from reldipy.utils import slope

# -------------------------------
# 1) Core building blocks
# -------------------------------


def per_case_member_variance(
    da_members: xr.DataArray, member_dim="member"
) -> xr.DataArray:
    """Unbiased sample variance across members per time: V_t = var(members, ddof=1)."""
    return da_members.var(member_dim, ddof=1)


def per_case_var_of_variance_unbiased(
    da_members: xr.DataArray, member_dim="member", assume_normal=False
) -> xr.DataArray:
    """
    Unbiased (distribution-free) estimator of Var(S^2 | case) per time (requires m>=4).
    Uses h/polykay formulas (unbiased μ4 and σ^4).
    Returns W_t with same dims as 'time' (and any extra broadcast dims except member).
    """
    m = da_members.sizes[member_dim]
    if assume_normal:
        S2 = da_members.var(member_dim, ddof=1)
        return 2.0 * (S2**2) / (m + 1)  # unbiased under normal members
    else:
        if m < 4:
            return xr.full_like(
                da_members.isel({member_dim: 0}).drop(member_dim), np.nan
            )

        X = da_members
        mean = X.mean(member_dim)
        C = X - mean  # center along members
        m2bar = (C**2).mean(member_dim)
        m4bar = (C**4).mean(member_dim)

        # unbiased sigma^2 (k2) and k4 (unbiased κ4), see earlier derivation
        k2 = (m * m2bar) / (m - 1)
        denom = (m - 1) * (m - 2) * (m - 3)

        # Guard against tiny m (already handled) or numerical zeros
        k4 = (m**2) * ((m + 1) * m4bar - 3 * (m - 1) * (m2bar**2)) / denom
        mu4_hat = k4 + 3 * (k2**2)

        W_t = (mu4_hat - ((m - 3) / (m - 1)) * (k2**2)) / m
        return W_t


def between_case_components(
    V: xr.DataArray, W: xr.DataArray, time_dim="time", clip_nonneg=True
) -> xr.Dataset:
    """
    Decompose Var(V) into signal (Var true variance) and noise:
      var_v      = Var_t[V_t]
      var_w      = mean_t[W_t]
      var_truevar= var_v - var_w  (>=0 if clip)
      mu_v       = mean_t[V_t]
      reliability_v = var_truevar / (var_truevar + var_w)
    """
    var_v = V.var(time_dim, ddof=1)
    var_w = W.mean(time_dim)
    var_truevar = var_v - var_w
    if clip_nonneg:
        var_truevar = xr.where(var_truevar < 0, 0, var_truevar)

    mu_v = V.mean(time_dim)
    denom = var_truevar + var_w
    reliability_v = xr.where(denom > 0, var_truevar / denom, np.nan)

    return xr.Dataset(
        dict(
            var_v=var_v,
            var_w=var_w,
            var_truevar=var_truevar,
            mu_v=mu_v,
            reliability_v=reliability_v,
        )
    )


def shrink_sigma2(
    S2: xr.DataArray, mu_v: xr.DataArray, var_truevar: xr.DataArray, var_w: xr.DataArray
) -> xr.DataArray:
    """Linear–Bayes shrinkage: σ̃² = μ + ρ (S² - μ),  ρ = var_truevar / (var_truevar + var_w)."""
    rho = xr.where((var_truevar + var_w) > 0, var_truevar / (var_truevar + var_w), 0)
    return mu_v + rho * (S2 - mu_v)


def linreg_via_covvar(x: xr.DataArray, y: xr.DataArray, dim="time") -> xr.Dataset:
    """
    OLS of y on x along 'dim' using Cov/Var; returns slope, intercept, r, R2, n.
    Works with xarray broadcasting; no SciPy needed.
    """
    x, y = xr.align(x, y, join="inner")
    xm, ym = x.mean(dim), y.mean(dim)
    xc, yc = x - xm, y - ym
    varx = (xc * xc).mean(dim)
    covxy = (xc * yc).mean(dim)

    slope = covxy / varx
    intercept = ym - slope * xm

    vary = (yc * yc).mean(dim)
    r = covxy / xr.apply_ufunc(np.sqrt, varx * vary)
    R2 = r**2
    n = xr.DataArray(x.sizes[dim])
    return xr.Dataset(dict(slope=slope, intercept=intercept, r=r, R2=R2, n=n))


def conditional_binned_mean(
    x: xr.DataArray,
    y: xr.DataArray,
    nbins=10,
    binning="quantile",
    time_dim="time",
    include_lowest=True,
) -> xr.Dataset:
    """
    Estimate E[y | x] by binning x and averaging y.
    Returns bin centers (x_center) and bin means (x_bin, y_bin).
    """

    out = bin_by_quantiles(
        xr.merge([x.rename("x"), y.rename("y")]),
        value_var="x",
        n_bins=nbins,
        along_dim=time_dim,
    ).mean()
    return out.rename(x="x_bin", y="y_bin", x_bins="x_center")


# -------------------------------
# 2) End-to-end diagnostic
# -------------------------------


def spread_skill_conditional(
    ds: xr.Dataset,
    time_dim="time",
    member_dim="member",
    nbins=10,
    binning="quantile",
    assume_normal=False,
) -> xr.Dataset:
    """
    Given ds with:
      - obs(time)
      - forecast(time, member)
    returns a Dataset with:
      - v: per-time sample variance across members (S^2)
      - w: per-time sampling variance of S^2
      - var_v, var_w, var_truevar, mu_v, reliability_v: between-case components
      - sigma2_tilde: shrunken estimate of σ_t^2
      - se: squared error e_t^2 of ensemble mean
      - reg: slope/intercept/R2 of E[se | sigma2_tilde] via OLS
      - binned curve: x_center, x_bin (σ̃²-bin means), y_bin (E[e²|bin])
    """
    # Ensemble mean forecast and squared errors
    fc_mean = ds["forecast"].mean(member_dim)
    e = ds["obs"] - fc_mean
    se = e**2  # (time,)
    enssize = ds["forecast"].sizes[member_dim]
    se_unbiased = se * (enssize / (enssize + 1))

    sigma2 = ds["true_variance"]

    # Per-time spread S^2 and its sampling variance W_t
    V = per_case_member_variance(ds["forecast"], member_dim=member_dim)  # (time,)
    W = per_case_var_of_variance_unbiased(
        ds["forecast"], member_dim=member_dim, assume_normal=assume_normal
    )  # (time,)

    # Between-case components over time
    comps = between_case_components(V, W, time_dim=time_dim, clip_nonneg=False)

    # Shrunken σ^2 estimate per time
    sigma2_tilde = shrink_sigma2(V, comps["mu_v"], comps["var_truevar"], comps["var_w"])

    # Conditional relation: regress e^2 on σ̃² (slope as skill)
    reg_corrected = linreg_via_covvar(sigma2_tilde, se_unbiased, dim=time_dim)

    reg = linreg_via_covvar(V, se_unbiased, dim=time_dim)

    # Binned estimate of E[e^2 | σ̃²]
    curve = conditional_binned_mean(
        V.rename("sigma2_tilde"),
        sigma2,
        # se_unbiased.rename("se"),
        nbins=nbins,
        binning=binning,
        time_dim=time_dim,
    )

    curve_corrected = conditional_binned_mean(
        sigma2_tilde.rename("sigma2_tilde"),
        se_unbiased.rename("se"),
        nbins=nbins,
        binning=binning,
        time_dim=time_dim,
    )

    # Pack outputs
    out = xr.Dataset(
        data_vars=dict(
            v=V.rename("v").assign_attrs(long_name="Sample spread S^2"),
            w=W.rename("w").assign_attrs(long_name="Sampling variance Var(S^2 | case)"),
            sigma2_tilde=sigma2_tilde.assign_attrs(
                long_name="Shrunken estimate of σ_t^2"
            ),
            se=se.assign_attrs(long_name="Squared error e_t^2"),
            se_unbiased=se_unbiased.assign_attrs(
                long_name="Unbiased (with ens. size) squared error e_t^2"
            ),
            var_v=comps["var_v"],
            var_w=comps["var_w"],
            var_truevar=comps["var_truevar"],
            mu_v=comps["mu_v"],
            reliability_v=comps["reliability_v"],
            slope=reg["slope"],
            intercept=reg["intercept"],
            R2=reg["R2"],
            n=reg["n"],
            slope_corrected=reg_corrected["slope"],
            x_center=curve["x_center"],
            x_bin=curve["x_bin"],
            y_bin=curve["y_bin"],
            x_center_corrected=curve_corrected["x_center"],
            x_bin_corrected=curve_corrected["x_bin"],
            y_bin_corrected=curve_corrected["y_bin"],
        )
    )
    return out
