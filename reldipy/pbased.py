import numpy as np
import xarray as xr
from reldipy.plotting import add_1to1_line
from accipy.plotting import legend_colored_labels_no_lines
import ultraplot as uplt


def reliability_for_quantile(ds, lower, upper, n_bins=10):
    """
    Compute reliability curve for one quantile interval [lower, upper).
    Returns mean forecast prob and observed freq grouped by probability bins.
    """

    # Boolean event indicator
    obs_event = ((ds.obs >= lower) & (ds.obs < upper)).astype(float)

    # Forecast probability
    p = ((ds.forecast >= lower) & (ds.forecast < upper)).mean("member")

    # Probability bins
    prob_edges = np.linspace(0, 1, n_bins + 1)

    # Merge to apply groupby_bins to both consistently
    merged = xr.merge([p.rename("p"), obs_event.rename("event_freq")])

    grouped = merged.groupby_bins(
        "p",
        bins=prob_edges,
        include_lowest=True,
    ).mean()

    return grouped.rename({"p_bins": "prob_bin"})


def compute_quantile_reliability(ds, quantiles=3, n_bins=10):
    """
    Compute reliability curves for all quantiles.
    Returns Dataset with dims: quantile × prob_bin × variables
    """

    edges = ds.obs.quantile(np.linspace(0, 1, quantiles + 1), dim="time").values

    curves = []

    for q in range(quantiles):
        lower = edges[q]
        upper = edges[q + 1] if q < quantiles - 1 else edges[q + 1] + 1e-12

        rel = reliability_for_quantile(ds, lower, upper, n_bins=n_bins)

        rel = rel.assign_coords(quantile_i=q).expand_dims("quantile_i")
        curves.append(rel)

    out = xr.concat(curves, dim="quantile_i")
    return out.dropna("prob_bin", how="all")


def plot_spread_error(ds_binned_means, slope, m, axis_lim=(0, 3)):
    fig, ax = uplt.subplots(refwidth=1.3)

    ax.plot(
        ds_binned_means.spread,
        ds_binned_means.unbiased_squared_error,
        marker="o",
        markersize=5,
        label=f"M={m}",
    )

    ax.text(
        0.99,
        0.01,
        f"Slope: {slope:.2f}",
        transform=ax.transAxes,
        size=8,
        ha="right",
        va="bottom",
    )

    ax.format(
        xlim=axis_lim,
        ylim=axis_lim,
        xlabel="Spread",
        ylabel="Squared error",
        aspect="equal",
        xlocator=0.5,
        ylocator=0.5,
    )

    add_1to1_line(ax)
    legend_colored_labels_no_lines(ax, loc="ul", frameon=False)

    return fig


def plot_quantile_reliability(ds_rel, quantiles):
    fig, ax = uplt.subplots(style="seaborn")
    markers = ["o", "^", "v", "s", "d", "x"]  # supports up to 6 quantiles

    for q in ds_rel.quantile_i.values:
        ax.plot(
            ds_rel.p.sel(quantile_i=q),
            ds_rel.event_freq.sel(quantile_i=q),
            marker=markers[q],
            label=f"Quantile {q.item()+1}/{quantiles}",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1)

    ax.format(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Forecast probability",
        ylabel="Observed frequency",
        title="Quantile-based Reliability Diagram",
    )

    legend_colored_labels_no_lines(ax, loc="ul", frameon=False, ncols=1)
    return fig, ax
