from typing import Optional, Tuple
from matplotlib import pyplot as plt
import numpy as np
import ultraplot as uplt
import s2stools
import seaborn as sns
import xarray as xr
from scipy.stats import linregress


def get_slope(x, y, coord):
    def _get_slope(x, y):
        b = linregress(x, y).slope
        return b

    # Apply across the specified coordinate
    slope = xr.apply_ufunc(
        _get_slope,
        x,
        y,
        input_core_dims=[[coord], [coord]],
        output_dtypes=[float],
    )
    return slope


def plot_spread_error_of_dataset(
    ds,
    groupby="spread",
    n_quantiles=8,
    plot_scatter=False,
    plot_kde=True,
    plot_hist=True,
    correction_factor_to_spread=None,
    ens_size=None,
    square_root_statistics=True,
    ax=None,
    lim=3,
):
    if ax is None:
        fig, ax = uplt.subplots(refwidth=1.2)
    else:
        fig = plt.gcf()

    if ens_size is None:
        raise NotImplementedError(
            "At the moment, the ens_size is required to compute the correction faactor. Not so nice to be honest."
        )
    else:
        m = ens_size

    exponent = 0.5 if square_root_statistics else 1

    groupby = ds[groupby]

    groups = s2stools.utils.groupby_quantiles(
        ds, groupby, np.linspace(0, 1, n_quantiles + 1)[1:-1], "time"
    )
    groups_mean = groups.mean()

    x_mean_plot = groups_mean.spread**exponent
    if correction_factor_to_spread is not None:
        y_mean_plot = (
            groups_mean.squared_error.pipe(correction_factor_to_spread, m, inverse=True)
            ** exponent
        )
    else:
        y_mean_plot = groups_mean.squared_error**exponent

    slope = get_slope(x_mean_plot, y_mean_plot, coord="spread_bins")
    print(f"Slope = {slope.values:.2f}")
    ax.text(
        lim * 0.98,
        0.02,
        f"slope = {slope.values:.2f}",
        ha="right",
        va="bottom",
        fontsize=9,
    )

    x_points_plot = ds.spread**exponent
    y_points_plot = ds.squared_error**exponent

    ax.plot(x_mean_plot, y_mean_plot, ls=":", lw=2, marker=".", c="k", zorder=100, s=6)

    if plot_kde:
        sns.kdeplot(
            x=x_points_plot,
            y=y_points_plot,
            fill=True,
            zorder=-1,
            cmap="PuRd",
            # cmap="custom",
            ax=ax,
            alpha=0.5,
            lw=0,
        )
    if plot_scatter:
        ax.scatter(x_points_plot, y_points_plot, s=2, alpha=0.1, c="green")
        pass

    ax.axvline(ds.spread.mean() ** exponent, lw=1, ls=":", c="k")
    ax.axhline(
        ds.squared_error.pipe(correction_factor_to_spread, m, inverse=True).mean()
        ** exponent,
        lw=1,
        ls=":",
        c="k",
    )

    if plot_hist:
        axp = ax.panel("top", space=0, width=0.2)
        kwargs = dict(bins=uplt.arange(0, 3, 0.1), color="grape2")

        axp.hist(x_points_plot, **kwargs)

        axp2 = ax.panel("right", space=0, width=0.3)
        axp2.histh(y_points_plot, **kwargs)

        axp.format(yticks=[], xlabel=ax.get_xlabel())
        axp2.format(xticks=[], ylabel=ax.get_ylabel())

    ax.plot([0, lim], [0, lim], c="gray6", zorder=0, lw=0.8)
    ax.format(
        aspect="equal",
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="Spread",
        ylabel="Error",
        xlocator=1,
        ylocator=1,
        xminorlocator=0.5,
        yminorlocator=0.5,
    )
    return fig, ax


def add_1to1_line(ax, lims: Optional[Tuple[float, float]] = None, **kwargs):
    if lims is None:
        ax_minimum = min(ax.get_xlim()[0], ax.get_ylim()[0])
        ax_maximum = max(ax.get_xlim()[1], ax.get_ylim()[1])
    else:
        ax_minimum, ax_maximum = lims

    default_kwargs = dict(lw=0.8, c="k", zorder=0)
    plot_kwargs = default_kwargs | kwargs
    ax.plot([ax_minimum, ax_maximum], [ax_minimum, ax_maximum], **plot_kwargs)


import numpy as np
import matplotlib.pyplot as plt


def hist_colormap(
    ax, data, bins=10, by="x", cmap="viridis", add_colorbar=True, N=None, **kwargs
):
    """
    Wrapper around ax.hist that colors bars with a colormap.

    Parameters
    ----------
    ax : matplotlib Axes
        Axis to draw on.
    data : array-like
        Input data.
    bins : int or sequence, default=10
        Passed to ax.hist.
    by : {"x", "count"}, default="x"
        How to map colors:
        - "x": by bin center position
        - "count": by bar height (frequency)
    cmap : str or Colormap, default="viridis"
        Colormap to use.
    add_colorbar : bool, default=True
        Whether to add a colorbar for reference.
    **kwargs : dict
        Additional keyword args forwarded to ax.hist (e.g. edgecolor).

    Returns
    -------
    counts : array
    bins : array
    patches : list of Rectangles
    colorbar : matplotlib Colorbar or None
    """
    counts, bins, patches = ax.hist(data, bins=bins, **kwargs)

    # cmap = plt.get_cmap(cmap)
    cmap = uplt.Colormap(cmap, N=N)

    if by == "x":
        values = 0.5 * (bins[:-1] + bins[1:])  # bin centers
    elif by == "count":
        values = counts
    else:
        raise ValueError("by must be 'x' or 'count'")

    # Normalize values to [0, 1] for colormap
    norm = plt.Normalize(vmin=np.min(values), vmax=np.max(values))

    for val, patch in zip(values, patches):
        patch.set_facecolor(cmap(norm(val)))

    cbar = None
    if add_colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        label = "bin center" if by == "x" else "count"
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label(label)

    return counts, bins, patches, cbar


def slope_cmap_and_levels():
    levels = np.arange(-0.4, 1.61, 0.4)
    print(levels)
    cmap = uplt.Colormap(
        uplt.Colormap("NegPos", right=0.4),
        "pink4_r",
        ["cyan"],
        uplt.Colormap("NegPos", left=0.7),
        N=len(levels) + 1,
        ratios=[3, 4, 2, 3],
    )
    return cmap, levels


def get_cmap_reliability_ratio():
    return uplt.Colormap(["grey3"], "fire", ["pink4"], ratios=[1, 10, 1])


def colored_text_legend(ax, *args, **kwargs):
    """
    Create a text-only legend where each label is colored according to
    the corresponding artist's color. Handles are ignored.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to use.
    *args :
        Arguments passed to `ax.legend` (labels, etc.)
    **kwargs :
        Additional arguments passed to `ax.legend` (loc, fontsize, etc.)
    """

    # get original handles + labels from axes
    handles, orig_labels = ax.get_legend_handles_labels()

    # remove empty or duplicate labels
    pairs = [(h, l) for h, l in zip(handles, orig_labels) if l]
    if not pairs:
        return None

    handles, orig_labels = zip(*pairs)

    # extract colors for each handle
    colors = []
    for h in handles:
        if hasattr(h, "get_color"):  # Lines
            colors.append(h.get_color())
        elif hasattr(h, "get_facecolor"):  # Patches (bars, fills)
            colors.append(h.get_facecolor())
        elif hasattr(h, "get_edgecolor"):
            colors.append(h.get_edgecolor())
        else:
            colors.append("black")  # Fallback

    # Build dummy artists: text-only legend
    # Use matplotlib's proxy artists
    text_proxies = [
        plt.Line2D([], [], linestyle="", marker="", color=c) for c in colors
    ]

    legend = ax.legend(text_proxies, *args, handlelength=0, handletextpad=0.2, **kwargs)

    # Color the text appropriately
    for txt, color in zip(legend.get_texts(), colors):
        txt.set_color(color)

    return legend
