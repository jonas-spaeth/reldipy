from collections.abc import Sequence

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


def sampling_variance_of_variance(
    ensemble_data: xr.DataArray,
    ens_dim: str,
) -> xr.DataArray:
    """
    Estimate the sampling variance of the unbiased sample variance.

    This function computes an unbiased estimator of ::

        Var(s^2 | case),

    where s^2 is the unbiased sample variance of the ensemble members
    along `ens_dim` (that is, with `ddof=1`).

    Mathematically, for ensemble size n >= 4, the estimator is ::

        Var_hat(s^2)
        = n / ((n - 2) * (n - 3)) * m4
          - (n**2 - 3) / (n * (n - 2) * (n - 3)) * (s^2)^2,

    where ::

        s^2 = (1 / (n - 1)) * sum_i (x_i - x̄)^2

    is the unbiased sample variance, and ::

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

    Var(ens_p) = p(1-p) / (n - 1)
    where:
    - n is ensemble size
    - p is the event probability
    """

    var_p = p * (1.0 - p) / (ens_size - 1)
    return var_p


def denoise_ensmean(
    forecasts: xr.DataArray,
    ens_dim: str = "number",
    case_dim: str = "start_date",
    return_beta: bool = False,
) -> xr.DataArray | tuple[xr.DataArray, xr.DataArray]:
    """
    DENOISE the ensemble mean by shrinking it toward the climatological mean.

    The adjusted ensemble mean is

        x*_j = x_clim + beta * (xbar_j - x_clim),

    where beta is the reliability ratio

        beta = 1 - Var(noise) / Var(xbar).

    Here:

    - Var(noise) is estimated as the mean sampling variance of the ensemble mean
      across cases: E_j[s_j^2 / m]
    - Var(xbar) is the variance of the ensemble mean across cases

    Parameters
    ----------
    forecasts : xr.DataArray
        Ensemble forecasts with ensemble members along `ens_dim`
        and forecast cases along `case_dim`.
    ens_dim : str, optional
        Name of ensemble dimension.
    case_dim : str, optional
        Name of case dimension.
    return_beta : bool, optional
        If True, also return the estimated shrinkage factor beta.

    Returns
    -------
    xr.DataArray
        Denoised ensemble mean.
    or
    tuple[xr.DataArray, xr.DataArray]
        (denoised ensemble mean, beta) if return_beta=True.
    """
    x = forecasts

    # Raw ensemble mean for each case
    ensmean = x.mean(ens_dim)

    # Climatological mean of ensemble means
    clim_mean = ensmean.mean(case_dim)

    # Mean sampling variance of the ensemble mean across cases
    noisevar = sampling_variance_of_mean(x, ens_dim=ens_dim)
    mean_noisevar = noisevar.mean(case_dim)

    # Variance of ensemble means across cases
    var_ensmeans = ensmean.var(case_dim, ddof=1)

    beta = reliability_ratio(noisevar=mean_noisevar, samplevar=var_ensmeans)

    denoised = clim_mean + beta * (ensmean - clim_mean)

    if return_beta:
        return denoised, beta
    return denoised


def denoise_ensprob(
    probabilities: xr.DataArray,
    ens_size: int,
    case_dim: str = "start_date",
    clip_beta: bool = True,
    clip_probs: bool = True,
    return_beta: bool = False,
    eps: float = 1e-12,
) -> xr.DataArray | tuple[xr.DataArray, xr.DataArray]:
    p = probabilities
    p_clim = p.mean(case_dim)

    noisevar = sampling_variance_of_probabilities(p, ens_size).mean(case_dim)
    samplevar = p.var(case_dim, ddof=1)

    beta = 1.0 - noisevar / xr.where(samplevar > eps, samplevar, eps)

    if clip_beta:
        beta = beta.clip(min=0.0, max=1.0)

    p_denoised = p_clim + beta * (p - p_clim)

    if clip_probs:
        p_denoised = p_denoised.clip(min=0.0, max=1.0)

    if return_beta:
        return p_denoised, beta
    return p_denoised


def expected_denoise_gain_mse(
    forecasts: xr.DataArray,
    ens_dim: str = "number",
    case_dim="start_date",
    ens_size_target: int | Sequence[int] | np.ndarray | None = None,
) -> xr.DataArray:
    """
    Expected MSE change from applying DENOISE to the ensemble mean.

    Returns MSE_denoised - MSE_raw.
    Negative values mean improvement.
    """
    ens_size_current = forecasts.sizes[ens_dim]
    if ens_size_target is None:
        ens_size_target = ens_size_current

    # Turn target ensemble sizes into a DataArray for broadcasting
    if np.isscalar(ens_size_target):
        ens_size_target_da = xr.DataArray(ens_size_target)
    else:
        target_dim = "ens_size_target"
        ens_size_target_da = xr.DataArray(
            np.asarray(ens_size_target),
            dims=(target_dim,),
            coords={target_dim: np.asarray(ens_size_target)},
        )

    ensmean = forecasts.mean(ens_dim)

    # Across-case variance of issued ensemble means
    var_ensmean = ensmean.var(case_dim, ddof=1)

    # Mean sampling variance of the ensemble mean
    noisevar_current = sampling_variance_of_mean(forecasts, ens_dim=ens_dim).mean(
        case_dim
    )

    # Infer signal variance
    signalvar = var_ensmean - noisevar_current
    signalvar = xr.where(signalvar > 0, signalvar, 0.0)

    # Scale noise variance to target ensemble size
    noisevar_target = noisevar_current * (ens_size_current / ens_size_target_da)

    return -(noisevar_target**2) / (signalvar + noisevar_target)


def expected_denoise_gain_brier_score(
    probabilities: xr.DataArray,
    ens_size_current: int,
    case_dim="start_date",
    ens_size_target: int | Sequence[int] | np.ndarray | None = None,
) -> xr.DataArray:
    """
    Expected Brier Score change from applying DENOISE.

    Returns BS_denoised - BS_raw.
    Negative values mean improvement.
    """
    if ens_size_target is None:
        ens_size_target = ens_size_current

    # Turn target ensemble sizes into a DataArray for broadcasting
    if np.isscalar(ens_size_target):
        ens_size_target_da = xr.DataArray(ens_size_target)
    else:
        target_dim = "ens_size_target"
        ens_size_target_da = xr.DataArray(
            np.asarray(ens_size_target),
            dims=(target_dim,),
            coords={target_dim: np.asarray(ens_size_target)},
        )

    var_probs = probabilities.var(case_dim, ddof=1)
    noisevar_current = sampling_variance_of_probabilities(
        probabilities, ens_size_current
    ).mean(case_dim)

    signalvar = var_probs - noisevar_current
    signalvar = xr.where(signalvar > 0, signalvar, 0.0)

    noisevar_target = noisevar_current * (ens_size_current / ens_size_target_da)

    return -(noisevar_target**2) / (signalvar + noisevar_target)


def denoise_ens_distribution(
    forecasts: xr.DataArray,
    ens_dim: str = "number",
    case_dim: str = "start_date",
    denoise_mean: bool = True,
    denoise_var: bool = True,
    return_betas: bool = False,
):
    """
    DENOISE ensemble forecasts by shrinking the ensemble mean and/or variance
    toward climatology.

    The transformation is

        x*_ij = mu*_j + sqrt(s2*_j / s2_j) * (x_ij - mu_j)

    where mu*_j and s2*_j are the denoised mean and variance.

    Parameters
    ----------
    forecasts : xr.DataArray
        Ensemble forecasts.
    ens_dim : str
        Ensemble member dimension.
    case_dim : str
        Case dimension.
    denoise_mean : bool
        Whether to denoise the ensemble mean.
    denoise_var : bool
        Whether to denoise the ensemble variance.
    return_betas : bool
        If True, return shrinkage factors.

    Returns
    -------
    xr.DataArray
        Denoised ensemble forecasts.
    """

    x = forecasts

    # ensemble statistics
    mu = x.mean(ens_dim)
    s2 = x.var(ens_dim, ddof=1)

    # climatological statistics
    mu_clim = mu.mean(case_dim)
    s2_clim = s2.mean(case_dim)

    beta_mu = None
    beta_var = None

    mu_star = mu
    s2_star = s2

    if denoise_mean:
        noise_mu = sampling_variance_of_mean(x, ens_dim).mean(case_dim)
        var_mu = mu.var(case_dim, ddof=1)
        beta_mu = reliability_ratio(noisevar=noise_mu, samplevar=var_mu)
        mu_star = mu_clim + beta_mu * (mu - mu_clim)

    if denoise_var:
        noise_var = sampling_variance_of_variance(x, ens_dim).mean(case_dim)
        var_var = s2.var(case_dim, ddof=1)
        beta_var = reliability_ratio(noisevar=noise_var, samplevar=var_var)
        s2_star = s2_clim + beta_var * (s2 - s2_clim)

    # rescale ensemble
    scale = xr.where(s2 > 0, np.sqrt(s2_star / s2), 1.0)
    x_star = mu_star + scale * (x - mu)

    if return_betas:
        return x_star, beta_mu, beta_var

    return x_star


def expected_relative_denoise_gain_mse(
    forecasts: xr.DataArray,
    ens_dim: str = "number",
    case_dim="start_date",
    ens_size_target: int | Sequence[int] | np.ndarray | None = None,
) -> xr.DataArray:
    m_current = forecasts.sizes[ens_dim]
    if ens_size_target is None:
        ens_size_target = m_current

    if np.isscalar(ens_size_target):
        m_target = xr.DataArray(ens_size_target)
    else:
        m_target = xr.DataArray(
            np.asarray(ens_size_target),
            dims=("ens_size_target",),
            coords={"ens_size_target": np.asarray(ens_size_target)},
        )

    _, beta_current = denoise_ensmean(
        forecasts,
        ens_dim=ens_dim,
        case_dim=case_dim,
        return_beta=True,
    )

    beta_target = beta_current / (
        beta_current + (1.0 - beta_current) * (m_current / m_target)
    )

    return -(1.0 - beta_target) / (m_target + 1)


def expected_relative_denoise_gain_brier_score(
    probabilities: xr.DataArray,
    ens_size_current: int,
    case_dim="start_date",
    ens_size_target: int | Sequence[int] | np.ndarray | None = None,
) -> xr.DataArray:
    if ens_size_target is None:
        ens_size_target = ens_size_current

    if np.isscalar(ens_size_target):
        m_target = xr.DataArray(ens_size_target)
    else:
        m_target = xr.DataArray(
            np.asarray(ens_size_target),
            dims=("ens_size_target",),
            coords={"ens_size_target": np.asarray(ens_size_target)},
        )

    _, beta_current = denoise_ensprob(
        probabilities,
        ens_size=ens_size_current,
        case_dim=case_dim,
        return_beta=True,
    )

    beta_target = beta_current / (
        beta_current + (1.0 - beta_current) * (ens_size_current / m_target)
    )

    return -(1.0 - beta_target) / (m_target + 1)