"""
Interactive PageRank explorer.

Run it with:

    streamlit run app.py

The app is a thin front end: all the mathematics comes from pagerank.py and all
the drawing from plots.py, exactly the same code the command-line report
(main.py) uses.  Streamlit re-runs this whole script from the top every time you
move a widget, so the flow is simply: read the input, compute, draw.
"""

import ast

import numpy as np
import streamlit as st

from pagerank import (
    build_link_matrix,
    eigen_pagerank,
    google_matrix,
    is_column_stochastic,
    page_order,
    power_method,
    random_links,
    rank_pages,
)
from plots import (
    SERIES,
    make_convergence_figure,
    make_graph_figure,
    observed_rate,
)

# ---------------------------------------------------------------------------
# Example link dictionaries, offered as buttons
# ---------------------------------------------------------------------------

FOUR_PAGE = "{1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}"
DANGLING = "{1: [2, 3], 2: [1], 3: [1, 2], 4: []}"


def format_links(links):
    """Render a link dictionary as multi-line text for the text box."""
    body = ",\n".join(f"    {page}: {targets}" for page, targets in links.items())
    return "{\n" + body + ",\n}"


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def parse_links(text):
    """Turn the contents of the text box into a link dictionary.

    Raises ValueError with a message aimed at the person typing, rather than
    letting a raw Python exception reach the screen.
    """
    if not text.strip():
        raise ValueError("The links box is empty.  Try something like "
                         "{1: [2, 3], 2: [1]}")

    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError) as error:
        raise ValueError(
            f"That is not valid Python: {error}.  A link dictionary looks like "
            "{1: [2, 3], 2: [1]} -- page 1 links to pages 2 and 3."
        ) from error

    if not isinstance(value, dict):
        raise ValueError(f"Expected a dict, but got a {type(value).__name__}.  "
                         "A link dictionary looks like {1: [2, 3], 2: [1]}.")

    links = {}
    for page, targets in value.items():
        if isinstance(targets, (str, bytes)) or not isinstance(
            targets, (list, tuple, set, frozenset)
        ):
            raise ValueError(
                f"Page {page!r} maps to a {type(targets).__name__}.  It should map "
                f"to a list of the pages it links to, like {page!r}: [2, 3].  "
                "Use [] for a page with no outlinks."
            )
        links[page] = list(targets)

    # The matrix builder sorts the pages, so the labels have to be comparable.
    try:
        page_order(links)
    except TypeError as error:
        raise ValueError(
            "The page names must all be the same kind: all numbers or all text, "
            "not a mixture of both."
        ) from error

    return links


# ---------------------------------------------------------------------------
# The calculation
# ---------------------------------------------------------------------------

def analyse(links, alpha, tol=1e-10, max_iter=1000):
    """Compute everything the page displays, reusing pagerank.py throughout."""
    pages = page_order(links)
    H = build_link_matrix(links)
    G = google_matrix(H, alpha=alpha)

    r_power, history = power_method(G, tol=tol, max_iter=max_iter)
    r_eigen = eigen_pagerank(G)

    # Eigenvalues of G, largest absolute value first.
    moduli = np.sort(np.abs(np.linalg.eigvals(G)))[::-1]
    lambda2 = float(moduli[1]) if len(moduli) > 1 else 0.0

    out_links = {page: sorted(set(links.get(page, []))) for page in pages}
    in_degree = {page: 0 for page in pages}
    for page in pages:
        for target in out_links[page]:
            if target in in_degree:
                in_degree[target] += 1

    return {
        "pages": pages,
        "H": H,
        "G": G,
        "r": r_eigen,
        "r_power": r_power,
        "history": history,
        "iterations": len(history) - 1,
        "converged": len(history) - 1 < max_iter,
        "lambda2": lambda2,
        "rate": observed_rate(np.abs(history - r_eigen).sum(axis=1)),
        "out_links": out_links,
        "in_degree": in_degree,
        "residual": float(np.abs(G @ r_eigen - r_eigen).max()),
        "method_gap": float(np.abs(r_power - r_eigen).max()),
        "dangling": [page for page in pages if not out_links[page]],
        "orphans": [page for page in pages if in_degree[page] == 0],
    }


def main():
    """Build the page. Streamlit re-runs this from the top on every interaction."""
    # ---------------------------------------------------------------------------
    # Page setup
    # ---------------------------------------------------------------------------

    st.set_page_config(page_title="PageRank explorer", page_icon="🔗", layout="wide")

    st.title("Matrix Eigenvalues and the Google PageRank Algorithm")
    st.caption(
        "PageRank is the eigenvector of the Google matrix G for eigenvalue 1. "
        "Edit the link dictionary or move the slider, and everything below "
        "recalculates. All the mathematics comes from `pagerank.py`."
    )

    # ---------------------------------------------------------------------------
    # Sidebar controls
    # ---------------------------------------------------------------------------

    with st.sidebar:
        st.header("The link graph")

        st.caption("Load an example:")
        # Setting the text area's session-state key before the widget is created
        # is what makes these buttons replace its contents.
        if st.button("4-page example", width="stretch"):
            st.session_state.links_text = FOUR_PAGE
        if st.button("Page with no outlinks", width="stretch"):
            st.session_state.links_text = DANGLING
        if st.button("Random 20 pages", width="stretch"):
            st.session_state.links_text = format_links(random_links(20, 3, seed=42))

        if "links_text" not in st.session_state:
            st.session_state.links_text = FOUR_PAGE

        links_text = st.text_area(
            "Links: each page, and the pages it links to",
            key="links_text",
            height=170,
            help="A Python dictionary. A missing page, or one with an empty list, "
                 "is a dangling page with no outlinks.",
        )

        st.divider()
        st.header("Parameters")

        alpha = st.slider(
            "Damping factor alpha",
            min_value=0.1, max_value=0.99, value=0.85, step=0.01,
            help="The probability that the random surfer follows a link instead of "
                 "jumping to a random page.",
        )

        with st.expander("Solver settings"):
            tol = st.select_slider(
                "Tolerance", options=[1e-6, 1e-8, 1e-10, 1e-12], value=1e-10,
                format_func=lambda value: f"{value:g}",
                help="Stop when the vector stops changing by more than this.",
            )
            max_iter = st.number_input(
                "Maximum iterations", min_value=10, max_value=100_000,
                value=1000, step=100,
            )

    # ---------------------------------------------------------------------------
    # Compute, or explain what is wrong with the input
    # ---------------------------------------------------------------------------

    try:
        links = parse_links(links_text)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if not links:
        st.warning("There are no pages to rank. Add at least one page to the "
                   "dictionary, for example {1: [2], 2: [1]}.")
        st.stop()

    results = analyse(links, alpha, tol=tol, max_iter=max_iter)
    pages = results["pages"]
    n = len(pages)
    r = results["r"]

    # ---------------------------------------------------------------------------
    # Headline numbers
    # ---------------------------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Pages", n)
    col2.metric("Iterations", results["iterations"],
                help="Iterations the power method needed to reach the tolerance.")
    col3.metric("|lambda_2(G)|", f"{results['lambda2']:.4f}",
                help="The second-largest eigenvalue modulus. The error shrinks by "
                     "roughly this factor per iteration.")
    col4.metric("Measured rate", f"{results['rate']:.3f}",
                help="The shrink factor measured from the iterations themselves "
                     "(blank when the run was too short to measure).")

    if not results["converged"]:
        st.warning(
            f"The power method stopped at the {max_iter:,}-iteration limit before "
            f"reaching the tolerance, so the scores below are still approximate. "
            f"A larger alpha and a tighter tolerance both need more iterations -- "
            f"raise the limit in Solver settings."
        )
    elif results["rate"] < alpha:
        st.caption(
            f"Converged in {results['iterations']} iterations. The error shrank by "
            f"about {results['rate']:.3f} per iteration, better than the worst case "
            f"alpha = {alpha} allows, because the true rate is "
            f"|lambda_2(G)| = {results['lambda2']:.3f}."
        )

    # ---------------------------------------------------------------------------
    # Checks
    # ---------------------------------------------------------------------------

    checks = [
        f"every column of H sums to 1 ({is_column_stochastic(results['H'])})",
        f"G r = r to within {results['residual']:.1e}",
        f"the power method and the eigenvector method agree to within "
        f"{results['method_gap']:.1e}",
        f"the scores sum to {r.sum():.10f}",
    ]
    st.success("Checked: " + "; ".join(checks) + ".")

    if results["dangling"]:
        st.info(
            f"Page(s) {', '.join(str(p) for p in results['dangling'])} have no "
            f"outlinks. Their column in H would be all zeros, which would leak "
            f"probability, so they are given a uniform column of 1/{n} instead."
        )
    if results["orphans"]:
        st.info(
            f"Page(s) {', '.join(str(p) for p in results['orphans'])} have no links "
            f"pointing at them. They still score above zero, because the damping "
            f"factor lets the surfer teleport there."
        )

    # ---------------------------------------------------------------------------
    # The table of scores
    # ---------------------------------------------------------------------------

    st.subheader("PageRank scores")

    top = float(r.max())
    table = [
        {
            "Rank": position,
            "Page": str(page),
            "PageRank": float(score),
            "Links out": len(results["out_links"][page]),
            "Links in": results["in_degree"][page],
        }
        for position, (page, score) in enumerate(rank_pages(r, pages), start=1)
    ]

    st.dataframe(
        table,
        hide_index=True,
        column_config={
            # The bar is scaled to the top page, so it shows relative standing.
            "PageRank": st.column_config.ProgressColumn(
                "PageRank", format="%.6f", min_value=0.0, max_value=top,
                color=SERIES[0],       # the same blue the figures use
                help="Bar length is relative to the highest-scoring page.",
            ),
            "Rank": st.column_config.NumberColumn("Rank", width="small"),
        },
    )

    # ---------------------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------------------

    graph_col, convergence_col = st.columns(2)

    with graph_col:
        st.pyplot(make_graph_figure(links, r, pages))

    with convergence_col:
        fig, _ = make_convergence_figure(
            results["history"], r, alpha, results["lambda2"]
        )
        st.pyplot(fig)

    # ---------------------------------------------------------------------------
    # Optional detail
    # ---------------------------------------------------------------------------

    with st.expander("The matrices H and G"):
        st.markdown(
            "Column *j* describes what page *j* does with its links, so every column "
            "sums to 1. The Google matrix is "
            "$G = \\alpha H + \\frac{1-\\alpha}{n}\\mathbf{1}\\mathbf{1}^T$."
        )
        labels = [str(page) for page in pages]
        for name, matrix, caption in (
            ("H", results["H"], "the link matrix"),
            ("G", results["G"], f"the Google matrix at alpha = {alpha:g}"),
        ):
            st.caption(f"{name} -- {caption}")
            st.dataframe(
                [
                    {"": f"to {label}", **{f"from {other}": float(matrix[i, j])
                                          for j, other in enumerate(labels)}}
                    for i, label in enumerate(labels)
                ],
                hide_index=True,
            )

    with st.expander("The first 10 iterations"):
        st.caption(
            "Iteration 0 is the uniform starting vector. Watch the numbers settle "
            "towards the answer in the table above."
        )
        st.dataframe(
            [
                {"Iteration": f"{k}" + (" (start)" if k == 0 else ""),
                 **{f"page {page}": float(results["history"][k][i])
                    for i, page in enumerate(pages)}}
                for k in range(min(11, len(results["history"])))
            ],
            hide_index=True,
            width="stretch",
        )

    st.caption("The same calculations, printed in full, are in `main.py` "
               "(`python main.py`).")


if __name__ == "__main__":
    main()
