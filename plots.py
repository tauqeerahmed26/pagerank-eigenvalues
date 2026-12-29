"""
Shared figure construction for the PageRank project.

Both entry points use these functions, so the command-line report (main.py) and
the interactive app (app.py) always draw the same picture:

    main.py  ->  fig = make_graph_figure(...);  fig.savefig("outputs/graph.png")
    app.py   ->  fig = make_graph_figure(...);  st.pyplot(fig)

Every make_* function returns a matplotlib Figure and does not save or display
it -- the caller decides what to do with it.
"""

import matplotlib
matplotlib.use("Agg")          # no GUI needed: figures are saved or handed to Streamlit
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

# Categorical colours used in fixed order (blue, orange, aqua) -- one colour
# per alpha, used consistently in every figure.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

# Sequential blue ramp, light -> dark, for encoding magnitude (PageRank).
SEQ_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]

SURFACE = "#fcfcfb"     # chart background
INK = "#0b0b0b"         # headings
INK_2 = "#52514e"       # body text
MUTED = "#898781"       # axis labels and ticks
GRID = "#e1e0d9"        # hairline gridlines
AXIS = "#c3c2b7"        # baseline / spines

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "text.color": INK,
    "axes.labelcolor": INK_2,
})


def style_axes(ax):
    """Recessive spines, hairline grid, muted ticks -- let the data be the loud part."""
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def observed_rate(errors, low=1e-12, high=1e-3):
    """The factor by which the error shrinks each iteration, measured from the data.

    Two details make this fiddly.  First, the error does not shrink smoothly:
    when the second eigenvalue is a complex pair the error rotates as it
    shrinks, so the ratio of one step to the next bounces around instead of
    settling.  We therefore measure the rate as the geometric mean across a
    window -- the total shrink over the window, raised to the power
    1/(steps in the window).

    Second, the window matters: skip the first few iterations, where
    eigenvalues other than the second still contribute, and skip the last few,
    where the error has fallen to the rounding-error floor and the ratio is
    meaningless noise.

    Returns nan if the run was too short to contain such a window, which
    happens when the method converges in only a handful of iterations.
    """
    errors = np.asarray(errors)[np.asarray(errors) > 0]
    inside = np.where((errors > low) & (errors < high))[0]
    if len(inside) < 5:
        return float("nan")

    first, last = inside[0], inside[-1]
    return float((errors[last] / errors[first]) ** (1.0 / (last - first)))


# ---------------------------------------------------------------------------
# The link graph
# ---------------------------------------------------------------------------

def make_graph_figure(links, r, pages, title=None, show_scores=None):
    """Draw the pages and links, with node size (and shade) showing PageRank.

    Parameters
    ----------
    links : dict
        The link dictionary the graph was built from.
    r : numpy.ndarray
        The PageRank vector, in the same order as `pages`.
    pages : list
        The page labels, as returned by pagerank.page_order.
    title : str, optional
        Figure title.  A sensible default is used if omitted.
    show_scores : bool, optional
        Whether to print each page's score under its name.  Defaults to doing
        it only when the graph is small enough for the labels to stay legible.
    """
    n = len(pages)

    graph = nx.DiGraph()
    graph.add_nodes_from(pages)
    for page, targets in links.items():
        if page in graph:
            for target in targets:
                graph.add_edge(page, target)

    # A bigger graph needs a bigger canvas, and more space between the nodes
    # (networkx's k is the preferred distance between them -- a larger k pushes
    # the layout apart), otherwise the nodes sit on top of each other.
    if n <= 12:
        figsize, k = (8, 6), 1.3
    else:
        figsize = (min(8 + 0.18 * (n - 12), 15), min(6 + 0.14 * (n - 12), 11))
        k = 1.3 * np.sqrt(n / 12)

    pos = nx.spring_layout(graph, seed=7, k=k)

    # Node area is proportional to the PageRank score.  Multiplying by n makes
    # the average page (score 1/n) a fixed size, so scores stay comparable
    # between different graphs; the extra factor shrinks the nodes on a crowded
    # graph while keeping every node in proportion to every other.
    sizes = 3000.0 * min(1.0, np.sqrt(12.0 / n)) * r * n

    # Colour adds the same information again on a light->dark blue ramp.
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    lo, hi = r.min(), r.max()
    shade = np.ones(len(r)) if hi == lo else (r - lo) / (hi - lo)
    colours = [ramp(0.15 + 0.85 * s) for s in shade]

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(SURFACE)

    # When two pages link to each other, bow the two arrows apart so that both
    # stay visible instead of drawing on top of one another.
    edges = list(graph.edges())
    curls = [
        ("arc3,rad=0.14" if u < v else "arc3,rad=-0.14")
        if graph.has_edge(v, u) else "arc3,rad=0.06"
        for u, v in edges
    ]

    nx.draw_networkx_edges(
        graph, pos, ax=ax, edgelist=edges, edge_color=AXIS, width=1.4,
        arrows=True, arrowsize=15, node_size=sizes, connectionstyle=curls,
    )
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=sizes, node_color=colours,
        edgecolors=SURFACE, linewidths=2,     # 2px surface ring keeps nodes legible
    )

    # Label each node with its name (and score).  The text colour flips to
    # white on the dark end of the ramp so it always stays readable.
    #
    # Label selectively: on a small graph every page can be named, but naming
    # all twenty nodes of a big one just makes a mess, so there only the most
    # important pages get a label -- which are the ones worth reading anyway.
    if show_scores is None:
        show_scores = n <= 12
    if n <= 12:
        labelled = range(n)
    else:
        labelled = sorted(range(n), key=lambda i: -r[i])[:10]

    for i in labelled:
        page = pages[i]
        rgb = ramp(0.15 + 0.85 * shade[i])[:3]
        luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        text_colour = "#ffffff" if luminance < 0.5 else INK
        label = f"Page {page}\n{r[i]:.3f}" if show_scores else f"Page {page}"
        ax.text(
            pos[page][0], pos[page][1], label,
            ha="center", va="center", fontsize=9,
            color=text_colour, fontweight="bold",
        )

    ax.set_title(
        title or f"Link graph ({n} pages)\n"
                 f"node size and shade both show the PageRank score",
        fontsize=12, color=INK, pad=12,
    )
    ax.axis("off")
    ax.margins(0.18)
    return fig


# ---------------------------------------------------------------------------
# Convergence
# ---------------------------------------------------------------------------

def make_convergence_figure(history, r_true, alpha, lambda2, title=None):
    """Log-scale plot of the error after each power-method iteration.

    Returns (fig, rate): the rate is the observed convergence factor, or nan if
    the run was too short to measure one.
    """
    # L1 distance between the iterate and the true PageRank vector.
    raw_errors = np.abs(history - r_true).sum(axis=1)
    rate = observed_rate(raw_errors)
    # A log axis cannot show 0, and once the method has fully converged the
    # error really is 0, so clip to a floor just above zero.
    errors = np.maximum(raw_errors, 1e-17)
    iterations = np.arange(len(errors))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    style_axes(ax)

    ax.semilogy(iterations, errors, color=SERIES[0], linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
    ax.plot(iterations[-1], errors[-1], "o", markersize=8, color=SERIES[0],
            markeredgecolor=SURFACE, markeredgewidth=2)

    # The measured rate is only meaningful when there were enough iterations to
    # measure it over, so say something vaguer when there were not.
    shrink = (f"that factor is {rate:.3f}, measured from the run "
              f"(|lambda_2| = {lambda2:.3f}); alpha = {alpha} is only the upper bound"
              if np.isfinite(rate) else
              f"alpha = {alpha} bounds the factor, and |lambda_2| = {lambda2:.3f} "
              f"is the rate itself")
    ax.text(0.5, 0.98,
            "a straight line on a log scale: the error shrinks by the same "
            f"factor every step\n{shrink}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, color=INK_2, linespacing=1.5)

    # A leader line keeps the end label off the curve it describes.
    ax.annotate(
        f"final error {errors[-1]:.1e}\nafter {iterations[-1]} iterations",
        xy=(iterations[-1], errors[-1]),
        xytext=(0.97, 0.38), textcoords="axes fraction",
        ha="right", va="center", fontsize=9, color=INK_2, linespacing=1.5,
        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1,
                        shrinkA=4, shrinkB=6),
    )

    ax.set_xlabel("iteration k")
    ax.set_ylabel("error  ||r_k - r||_1   (log scale)")
    ax.set_title(title or "Convergence of the power method",
                 fontsize=12, color=INK, pad=12)
    ax.set_xlim(-1, iterations[-1] * 1.02)
    # Headroom above the curve so the caption has somewhere clear to sit.
    ax.set_ylim(bottom=errors.min() / 4, top=errors.max() * 100)
    return fig, rate


# ---------------------------------------------------------------------------
# Comparing damping factors
# ---------------------------------------------------------------------------

def make_alpha_comparison_figure(results, title=None):
    """Two panels: iterations needed per alpha, and the convergence curves.

    `results` needs the keys alpha, iterations and errors, as built by
    main.compare_alphas and app.analyse.
    """
    labels = [f"alpha = {a:g}" for a in results["alpha"]]
    count = len(labels)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
    fig.subplots_adjust(wspace=0.28)

    # ---- left: how many iterations each alpha needed ---------------------
    style_axes(ax1)
    positions = np.arange(count)
    bars = ax1.bar(positions, results["iterations"], width=0.5,
                   color=SERIES[:count], zorder=3)
    # Direct labels on the caps; also the relief the lighter hues need.
    for bar, iterations in zip(bars, results["iterations"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, iterations, f"{iterations:,}",
                 ha="center", va="bottom", fontsize=10, color=INK,
                 fontweight="bold")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("iterations to converge")
    ax1.set_title("Iterations needed", fontsize=11.5, color=INK, pad=10)
    ax1.set_ylim(0, max(results["iterations"]) * 1.18)
    ax1.grid(axis="x", visible=False)

    # ---- right: the full convergence curves ------------------------------
    style_axes(ax2)
    for i, alpha in enumerate(results["alpha"]):
        # Clip to a floor: a log axis cannot show an error of exactly 0.
        errors = np.maximum(results["errors"][i], 1e-17)
        ax2.semilogy(np.arange(len(errors)), errors,
                     color=SERIES[i], linewidth=2, label=f"alpha = {alpha:g}",
                     solid_capstyle="round")
    ax2.set_xlabel("iteration k")
    ax2.set_ylabel("error  ||r_k - r||_1   (log scale)")
    ax2.set_title("Convergence history", fontsize=11.5, color=INK, pad=10)
    legend = ax2.legend(frameon=False, fontsize=10, loc="upper right")
    for text in legend.get_texts():
        text.set_color(INK_2)

    fig.suptitle(title or "Effect of the damping factor alpha",
                 fontsize=13, color=INK, y=1.02)
    return fig
