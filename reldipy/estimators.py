import xarray as xr
import numpy as np


def _between_stats_block(arr, *, assume_normal=False, clip_nonneg=True):
    """
    arr: ndarray with shape (..., n_case, n_member)

    Returns 6 arrays:
      var_truevar, var_v, var_w, reliability_v, v, w
    Shapes:
      - first four: (...,)          (scalars per loop point)
      - v, w:       (..., n_case)   (per-case arrays)
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim < 2:
        raise ValueError("Expected at least 2 dims: (..., case, member)")

    n_case, n_member = arr.shape[-2], arr.shape[-1]
    loop_shape = arr.shape[:-2]

    # Not enough data
    if n_case < 2 or n_member < 2:
        s = loop_shape
        s_case = loop_shape + (n_case,)
        nan0 = np.full(s, np.nan)
        nanC = np.full(s_case, np.nan)
        return nan0, nan0, nan0, nan0, nanC, nanC

    # Flatten loop dims -> (L, n_case, n_member)
    L = int(np.prod(loop_shape)) if loop_shape else 1
    A = arr.reshape(L, n_case, n_member)

    # Per-case unbiased member variance V_t
    V = A.var(axis=2, ddof=1)  # (L, n_case)

    # Per-case sampling variance W_t = Var(V_t | case)
    if assume_normal:
        W = (2.0 / (n_member - 1)) * (V**2)
    else:
        C = A - A.mean(axis=2, keepdims=True)
        m2 = np.mean(C**2, axis=2)
        m4 = np.mean(C**4, axis=2)
        k2 = (n_member * m2) / (n_member - 1)  # unbiased σ²
        denom = (n_member - 1) * (n_member - 2) * (n_member - 3)
        if denom <= 0:
            W = np.full_like(V, np.nan)
        else:
            k4 = (n_member**2 * ((n_member + 1) * m4 - 3 * (n_member - 1) * (m2**2))) / denom
            mu4_hat = k4 + 3 * (k2**2)
            W = (mu4_hat - ((n_member - 3) / (n_member - 1)) * (k2**2)) / n_member

    # Across-case aggregates (axis=1)
    var_v = np.var(V, axis=1, ddof=1)  # (L,)
    var_w = np.mean(W, axis=1)  # (L,)
    var_truevar = var_v - var_w  # (L,)
    if clip_nonneg:
        var_truevar = np.maximum(var_truevar, 0.0)

    denom = var_truevar + var_w
    reliability_v = np.where(denom > 0, var_truevar / denom, np.nan)

    # Reshape back
    def r0(x):
        return x.reshape(loop_shape)

    def rc(x):
        return x.reshape(loop_shape + (n_case,))

    return r0(var_truevar), r0(var_v), r0(var_w), r0(reliability_v), rc(V), rc(W)


def xr_between_var_of_true_var(
    da_members: xr.DataArray,
    *,
    case_dim: str = "start_date",
    member_dim: str = "number",
    assume_normal: bool = False,
    clip_nonneg: bool = True,
) -> xr.Dataset:
    """Compute variance-of-variance diagnostics with per-case outputs."""
    for d in (case_dim, member_dim):
        if d not in da_members.dims:
            raise ValueError(f"Missing required dimension '{d}' in da_members.")

    n_cases = da_members.sizes[case_dim]

    var_truevar, var_v, var_w, reliability_v, v, w = xr.apply_ufunc(
        _between_stats_block,
        da_members,
        input_core_dims=[[case_dim, member_dim]],
        output_core_dims=[[], [], [], [], [case_dim], [case_dim]],
        output_dtypes=[float, float, float, float, float, float],
        dask_gufunc_kwargs=dict(output_sizes={case_dim: n_cases}),
        dask="parallelized",
        vectorize=False,
        kwargs=dict(assume_normal=assume_normal, clip_nonneg=clip_nonneg),
    )

    keep_coords = {k: v for k, v in da_members.coords.items() if k not in (case_dim, member_dim)}
    return xr.Dataset(
        dict(
            var_truevar=var_truevar.assign_attrs(
                long_name="Between-case variance of true variance σ²"
            ),
            var_v=var_v.assign_attrs(long_name="Across-case variance of sample variance V_t"),
            var_w=var_w.assign_attrs(long_name="Mean within-case sampling variance of V_t"),
            reliability_v=reliability_v.assign_attrs(
                long_name="Reliability of V_t as proxy for σ²",
                formula="var_truevar / (var_truevar + var_w)",
            ),
            v=v.assign_attrs(long_name="Per-case sample variance V_t"),
            w=w.assign_attrs(long_name="Per-case sampling variance Var(V_t|case)"),
        ),
        coords=keep_coords | {case_dim: da_members[case_dim]},
    )
