import xarray as xr


def slope(x: xr.DataArray, y: xr.DataArray, dim=None) -> float:
    """Calculate the slope of y with respect to x using linear regression.

    Parameters
    ----------
    x : xr.DataArray
        The independent variable.
    y : xr.DataArray
        The dependent variable.

    Returns
    -------
    float
        The slope of y with respect to x.
    """
    cov = xr.cov(x, y, ddof=0, dim=dim)
    var = x.var(dim=dim, ddof=0)
    # return (cov / var).values.item()
    return cov / var
