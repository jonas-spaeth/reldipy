import xarray as xr


def spread_error_stats(
    forecast: xr.DataArray,
    analysis: xr.DataArray,
    ens_dim="number",
    spread_unbiased: bool = True,
    error_unbiased: bool = True,
    ens_size: int | None = None,
) -> xr.Dataset:
    """
    Compute ensemble variance and squared error between ensemble mean and analysis.

    Args:
        forecast (xr.DataArray): Forecast ensemble with an ensemble dimension.
        analysis (xr.DataArray): Analysis data without an ensemble dimension.
        ens_dim (str): Name of the ensemble dimension in the forecast data. Defaults to "number".
        spread_unbiased (bool): Whether to apply Bessel's correction to the ensemble variance. Defaults to True.
        error_unbiased (bool): Whether to apply a correction factor to the squared error. Defaults to True.
        ens_size (int | None): Size of the ensemble. If None, it will be inferred from the forecast data.

    Returns:
        xr.Dataset: A dataset containing the ensemble variance, squared error, and ensemble size.
    """

    if ens_size is None:
        ens_size = forecast.sizes[ens_dim]
    assert isinstance(ens_size, int)

    ens_mean = forecast.mean(dim=ens_dim)
    ens_var = forecast.var(dim=ens_dim, ddof=1 if spread_unbiased else 0)
    if ens_dim in analysis.dims and analysis[ens_dim].size == 1:
        analysis = analysis.squeeze(dim=ens_dim, drop=True)

    squ_err = squared_error(
        ens_mean=ens_mean,
        obs=analysis,
        ens_size=ens_size,
        unbiased=error_unbiased,
    )

    ds = xr.Dataset(
        data_vars=dict(ens_variance=ens_var, squared_error=squ_err, ens_size=ens_size)
    )
    return ds


def squared_error(
    ens_mean: xr.DataArray,
    obs: xr.DataArray,
    ens_size: int,
    unbiased: bool = True,
) -> xr.DataArray:
    """
    Compute squared-error terms from ensemble mean and observations.
    """
    raw_se = (ens_mean - obs) ** 2
    if unbiased:
        unbias_se = (ens_size / (ens_size + 1)) * raw_se
        return unbias_se
    else:
        return raw_se


def brier_score(
    probabilities: xr.DataArray,
    observations: xr.DataArray,
    case_dim: str = "start_date",
) -> xr.DataArray:
    """
    Compute the mean Brier Score (BS) for binary events.

    Parameters
    ----------
    probabilities : xr.DataArray
        Forecast probabilities in [0, 1], with dimension `case_dim`.
    observations : xr.DataArray
        Binary observations (0 or 1), with dimension `case_dim`.
    case_dim : str, optional
        Name of the case dimension.

    Returns
    -------
    xr.DataArray
        Mean Brier Score over `case_dim`.
    """
    return ((probabilities - observations) ** 2).mean(case_dim)


def ranked_probability_score(probabilities, observations, category_dim="quantile"):
    """
    Compute the ranked probability score for multi-category events.

    Parameters
    ----------
    probabilities : xr.DataArray
        The predicted probabilities for each category.
        Should have dimensions corresponding to case_dim and category_dim.
    observations : xr.DataArray
        The observed category indicators (one-hot encoded).
        Should have the same dimensions as probabilities.
    category_dim : str, optional
        Name of the category dimension. Default is "quantile".

    Returns
    -------
    xr.DataArray
        The ranked probability score for each case, averaged over the category dimension.
    """
    # Compute the cumulative sums over the category dimension
    cum_prob = probabilities.cumsum(dim=category_dim)
    cum_obs = observations.cumsum(dim=category_dim)

    # Compute the squared differences between cumulative probabilities and cumulative observations
    squared_diff = (cum_prob - cum_obs) ** 2

    # Average over the category dimension to get the RPS for each case
    rps = squared_diff.mean(dim=category_dim)

    return rps


def crps(
    forecast: xr.DataArray,
    analysis: xr.DataArray,
    ens_dim: str = "number",
    case_dim: str | None = "start_date",
) -> xr.DataArray:
    """
    Compute the CRPS for an ensemble forecast.

    Parameters
    ----------
    forecast : xr.DataArray
        Ensemble forecast with ensemble dimension `ens_dim`.
    analysis : xr.DataArray
        Verifying observation without ensemble dimension.
    ens_dim : str, optional
        Name of the ensemble dimension.
    case_dim : str | None, optional
        If provided, average over this dimension and return mean CRPS.
        If None, return CRPS per case.

    Returns
    -------
    xr.DataArray
        CRPS per case, or mean CRPS if `case_dim` is provided.
    """
    if ens_dim in analysis.dims and analysis[ens_dim].size == 1:
        analysis = analysis.squeeze(dim=ens_dim, drop=True)

    m = forecast.sizes[ens_dim]

    term1 = abs(forecast - analysis).mean(dim=ens_dim)

    x1 = forecast.rename({ens_dim: f"{ens_dim}_1"})
    x2 = forecast.rename({ens_dim: f"{ens_dim}_2"})
    term2 = abs(x1 - x2).mean(dim=(f"{ens_dim}_1", f"{ens_dim}_2"))

    crps_casewise = term1 - 0.5 * term2

    if case_dim is not None:
        return crps_casewise.mean(dim=case_dim)
    return crps_casewise


def acrps(
    forecast: xr.DataArray,
    analysis: xr.DataArray,
    ens_dim: str = "number",
    case_dim: str | None = "start_date",
) -> xr.DataArray:
    """
    Compute the adjusted / fair CRPS (aCRPS) for an ensemble forecast.

    Parameters
    ----------
    forecast : xr.DataArray
        Ensemble forecast with ensemble dimension `ens_dim`.
    analysis : xr.DataArray
        Verifying observation without ensemble dimension.
    ens_dim : str, optional
        Name of the ensemble dimension.
    case_dim : str | None, optional
        If provided, average over this dimension and return mean aCRPS.
        If None, return aCRPS per case.

    Returns
    -------
    xr.DataArray
        aCRPS per case, or mean aCRPS if `case_dim` is provided.
    """
    if ens_dim in analysis.dims and analysis[ens_dim].size == 1:
        analysis = analysis.squeeze(dim=ens_dim, drop=True)

    m = forecast.sizes[ens_dim]
    if m < 2:
        raise ValueError("aCRPS requires at least 2 ensemble members.")

    term1 = abs(forecast - analysis).mean(dim=ens_dim)

    x1 = forecast.rename({ens_dim: f"{ens_dim}_1"})
    x2 = forecast.rename({ens_dim: f"{ens_dim}_2"})
    pairwise_abs = abs(x1 - x2)

    idx1 = xr.DataArray(range(m), dims=[f"{ens_dim}_1"])
    idx2 = xr.DataArray(range(m), dims=[f"{ens_dim}_2"])
    offdiag = idx1 != idx2

    term2 = pairwise_abs.where(offdiag).sum(dim=(f"{ens_dim}_1", f"{ens_dim}_2")) / (
        m * (m - 1)
    )

    acrps_casewise = term1 - 0.5 * term2

    if case_dim is not None:
        return acrps_casewise.mean(dim=case_dim)
    return acrps_casewise
