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
