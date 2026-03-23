import matplotlib.pyplot as plt
import numpy as np
import ultraplot as uplt


def add_1to1_line(ax, lims: tuple[float, float] | None = None, **kwargs):
    if lims is None:
        ax_minimum = min(ax.get_xlim()[0], ax.get_ylim()[0])
        ax_maximum = max(ax.get_xlim()[1], ax.get_ylim()[1])
    else:
        ax_minimum, ax_maximum = lims

    default_kwargs = dict(lw=0.8, c="k", zorder=0)
    plot_kwargs = default_kwargs | kwargs
    ax.plot([ax_minimum, ax_maximum], [ax_minimum, ax_maximum], **plot_kwargs)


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


def slope_cmap_and_levels():
    import numpy as np
    import ultraplot as uplt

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
