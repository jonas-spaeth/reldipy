import numpy as np
import xarray as xr

FloatOrArrayLike = float | xr.DataArray | np.ndarray


def ideal_slope_ensmean_obsmean(
    forecasts: xr.DataArray, ens_dim="number", case_dim="start_date"
):
    """
    Compute theoretical slope of linear regression of observation means on ensemble means,
    assuming perfect reliability.

    Computes sampling variance of ensemble means and uses it to compute the reliability ratio.

    Parameters
    ----------
    forecasts : xr.DataArray
        Ensemble forecasts with ensemble members along dimension `ens_dim`.
    ens_dim : str, optional
        Name of the ensemble member dimension. Default is "number".
    case_dim : str, optional
        Name of the case dimension (e.g., forecast initialization time). Default is "start_date".

    Returns
    -------
    xr.DataArray
        Theoretical ideal slope of regression of observation means on ensemble means.
    """

    # Sampling variance of each forecast
    noisevar = sampling_variance_of_mean(forecasts, ens_dim)
    # Mean noise variance across cases
    mean_noisevar = noisevar.mean(case_dim)
    # Variance of ensemble means across cases
    ensmean = forecasts.mean(ens_dim)
    var_ensmeans = ensmean.var(case_dim, ddof=1)

    rel_ratio = reliability_ratio(noisevar=mean_noisevar, samplevar=var_ensmeans)
    return rel_ratio


def ideal_slope_ensvar_squerr(
    forecasts: xr.DataArray, ens_dim="number", case_dim="start_date"
):
    """
    Compute theoretical slope of linear regression of squared observations on ensemble variances,
    assuming perfect reliability.

    Computes sampling variance of ensemble variances and uses it to compute the reliability ratio.

    Parameters
    ----------
    forecasts : xr.DataArray
        Ensemble forecasts with ensemble members along dimension `ens_dim`.
    ens_dim : str, optional
        Name of the ensemble member dimension. Default is "number".
    case_dim : str, optional
        Name of the case dimension (e.g., forecast initialization time). Default is "start_date".

    Returns
    -------
    xr.DataArray
        Theoretical ideal slope of regression of squared observations on ensemble variances.
    """

    # Sampling variance of each forecast variance
    noisevar = sampling_variance_of_variance(forecasts, ens_dim)
    # Mean noise variance across cases
    mean_noisevar = noisevar.mean(case_dim)
    # Variance of ensemble variances across cases
    ensvar = forecasts.var(ens_dim, ddof=1)
    var_ensvars = ensvar.var(case_dim, ddof=1)
    rel_ratio = reliability_ratio(noisevar=mean_noisevar, samplevar=var_ensvars)
    return rel_ratio


def ideal_slope_ensprob_obsfreq(probabilities, ens_size, case_dim="start_date"):
    """
    Compute theoretical slope of linear regression of observation frequencies on ensemble probabilities,
    assuming perfect reliability.

    Computes sampling variance of ensemble probabilities and uses it to compute the reliability ratio.

    Parameters
    ----------
    probabilities : xr.DataArray
        Ensemble probabilities with cases along dimension `casedim`.
    ens_size : int
        Number of ensemble members.
    casedim : str, optional
        Name of the case dimension (e.g., forecast initialization time). Default is "start_date".

    Returns
    -------
    xr.DataArray
        Theoretical ideal slope of regression of observation frequencies on ensemble probabilities.
    """

    # sampling variance of each forecast probability
    noisevar = sampling_variance_of_probabilities(probabilities, ens_size)
    # mean noise variance across cases
    mean_noisevar = noisevar.mean(case_dim)
    # variance of ensemble probabilities across cases
    var_ensprobs = probabilities.var(case_dim, ddof=1)
    rel_ratio = reliability_ratio(noisevar=mean_noisevar, samplevar=var_ensprobs)
    return rel_ratio


def reliability_ratio(
    noisevar: FloatOrArrayLike | None = None,
    popvar: FloatOrArrayLike | None = None,
    samplevar: FloatOrArrayLike | None = None,
):
    """Compute the reliability ratio given exactly two of the three variances.

    The reliability ratio is defined as::

        popvar / (noisevar + popvar)
        = 1 - noisevar / samplevar
        = popvar / samplevar

    Parameters
    ----------
    noisevar : float or array-like, optional
        Variance of the noise term (e.g., sampling uncertainty in finite ensembles).
    popvar : float or array-like, optional
        Variance of the population (signal) term.
    samplevar : float or array-like, optional
        Variance of the sample (total) term.

    Returns
    -------
    float or array-like
        The reliability ratio (same type/broadcasting behavior as inputs).

    Raises
    ------
    ValueError
        If not exactly two of ``noisevar``, ``popvar``, and ``samplevar`` are provided.
    """
    provided = (noisevar is not None) + (popvar is not None) + (samplevar is not None)
    if provided != 2:
        raise ValueError(
            "Exactly two of noisevar, popvar, and samplevar must be provided."
        )

    # Compute the missing quantity
    if noisevar is None:
        noisevar = samplevar - popvar  # type: ignore[operator]
    elif popvar is None:
        popvar = samplevar - noisevar  # type: ignore[operator]
    elif samplevar is None:
        samplevar = noisevar + popvar  # type: ignore[operator]

    return 1 - noisevar / samplevar  # type: ignore[operator]


def sampling_variance_of_mean(
    ensemble_data: xr.DataArray, ens_dim: str
) -> xr.DataArray:
    """
    Compute the sampling variance of the ensemble mean per case.

    Var(ens_mean) = sigma^2 / n
    where:
    - n is ensemble size
    - sigma^2 is the member variance
    """

    x: xr.DataArray = ensemble_data
    ens_size = x.sizes[ens_dim]
    sigma2 = x.var(ens_dim, ddof=1)

    var_mean = sigma2 / ens_size
    return var_mean


import xarray as xr


def sampling_variance_of_variance(
    ensemble_data: xr.DataArray,
    ens_dim: str,
) -> xr.DataArray:
    """
    Estimate the sampling variance of the unbiased sample variance.

    This function computes an unbiased estimator of

        Var(s^2 | case),

    where s^2 is the unbiased sample variance of the ensemble members
    along `ens_dim` (that is, with `ddof=1`).

    Mathematically, for ensemble size n >= 4, the estimator is

        Var_hat(s^2)
        = n / ((n - 2) * (n - 3)) * m4
          - (n**2 - 3) / (n * (n - 2) * (n - 3)) * (s^2)^2,

    where

        s^2 = (1 / (n - 1)) * sum_i (x_i - x̄)^2

    is the unbiased sample variance, and

        m4 = (1 / n) * sum_i (x_i - x̄)^4

    is the sample fourth central moment.

    This is the exact unbiased estimator of the conditional sampling
    variance of s^2 under the assumption that ensemble members are
    independent and identically distributed draws from a common
    case-specific population with finite fourth moment.

    Parameters
    ----------
    ensemble_data : xr.DataArray
        Ensemble members stored in an xarray DataArray. The array must
        contain the dimension specified by `ens_dim`. All other
        dimensions are preserved.
    ens_dim : str
        Name of the ensemble-member dimension.

    Returns
    -------
    xr.DataArray
        An array with the same dimensions as `ensemble_data` except
        for `ens_dim`, containing the unbiased estimate of the sampling
        variance of the unbiased sample variance.

    Raises
    ------
    ValueError
        If fewer than 4 ensemble members are available, since the
        estimator is undefined for n < 4.

    Examples
    --------
    >>> eps = sampling_variance_of_variance(ds["forecast"], ens_dim="member")
    >>> eps_mean = eps.mean("time")
    """

    n = ensemble_data.sizes[ens_dim]
    if n < 4:
        raise ValueError("Need at least 4 ensemble members.")

    xbar = ensemble_data.mean(ens_dim)
    centered = ensemble_data - xbar

    m4 = (centered**4).mean(ens_dim)
    s2 = ensemble_data.var(ens_dim, ddof=1)

    return n / ((n - 2) * (n - 3)) * m4 - (n**2 - 3) / (n * (n - 2) * (n - 3)) * (s2**2)


def sampling_variance_of_probabilities(p: xr.DataArray, ens_size: int) -> xr.DataArray:
    """
    Compute the sampling variance of the ensemble probability per case.

    Var(ens_p) = p(1-p) / n
    where:
    - n is ensemble size
    - p is the event probability
    """

    var_p = p * (1.0 - p) / (ens_size - 1)
    return var_p
