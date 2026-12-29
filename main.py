"""
Matrix Eigenvalues and the Google PageRank Algorithm
====================================================

Runs every experiment for the project and saves the figures and tables to
outputs/.  Run it with:

    python main.py

What it does, in order:
  1. builds H and G for the 4-page example and prints them
  2. prints the eigenvalues of G and checks the theory (1 is the largest,
     everything else has |lambda| <= alpha)
  3. computes PageRank twice -- by the power method and by eigendecomposition
     -- and verifies that the two agree and that G r = r
  4. prints the final ranking
  5. saves the first 10 iterations to outputs/iterations.csv
  6. saves the link diagram   to outputs/graph.png
  7. saves the convergence plot to outputs/convergence.png
  8. compares alpha = 0.5, 0.85, 0.99 -> outputs/alpha_comparison.png
  9. repeats the whole thing on a random 20-page graph, and times both
     methods on larger graphs
 10. runs the assert-based test against the known result
"""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    make_alpha_comparison_figure,
    make_convergence_figure,
    make_graph_figure,
    observed_rate,
)

# ---------------------------------------------------------------------------
# Output location
# ---------------------------------------------------------------------------

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def save(fig, path):
    """Write a figure to disk and free it."""
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Small printing helpers (plain text, no extra libraries needed)
# ---------------------------------------------------------------------------

def section(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def format_matrix(M, pages, fmt="{:.4f}"):
    """Print a matrix as a labelled table.  Columns are sources, rows are targets.

    H[i, j] is the share of page j's importance that flows to page i, so
    column j tells you everything page j does with its links.
    """
    cell = 10
    head = " " * 12 + "".join(f"{'from ' + str(p):>{cell}}" for p in pages)
    rows = [head, " " * 12 + "-" * (cell * len(pages))]
    for i, p in enumerate(pages):
        values = "".join(f"{fmt.format(M[i, j]):>{cell}}" for j in range(len(pages)))
        rows.append(f"{'to ' + str(p):>10}  {values}")
    return "\n".join(rows)


def format_vector(r, pages, fmt="{:.6f}"):
    return "  ".join(f"page {p} = {fmt.format(v)}" for p, v in zip(pages, r))


def print_ranking(r, pages, title):
    print(f"\n{title}")
    print(f"  {'rank':<6}{'page':<8}{'PageRank score':>16}")
    for position, (page, score) in enumerate(rank_pages(r, pages), start=1):
        print(f"  {position:<6}{page:<8}{score:>16.6f}")


# ---------------------------------------------------------------------------
# 1-5.  The four-page example
# ---------------------------------------------------------------------------

def run_four_page_example(links, alpha):
    section("1. THE FOUR-PAGE EXAMPLE")

    print(f"\nlinks = {links}")
    print("\n(page -> the pages it links to)\n")

    H = build_link_matrix(links)
    pages = page_order(links)
    n = len(pages)

    print("Link matrix H  (H[i, j] = share of page j's importance sent to page i)")
    print(format_matrix(H, pages))
    print(f"\nEvery column sums to 1: {np.allclose(H.sum(axis=0), 1.0)}"
          f"   (so H is column-stochastic: {is_column_stochastic(H)})")
    print("Page 3 has one outlink, so column 3 is a single 1 in row 1;")
    print("page 1 spreads its importance over three pages, so column 1 holds 1/3.")

    # ---- 2. the Google matrix and its eigenvalues ------------------------
    section("2. THE GOOGLE MATRIX AND ITS EIGENVALUES")

    G = google_matrix(H, alpha=alpha)
    print(f"G = {alpha} * H + (1 - {alpha})/{n} * ones({n}, {n})\n")
    print(format_matrix(G, pages))

    print("\nEigenvalues of G")
    eigenvalues = np.linalg.eigvals(G)
    order = np.argsort(-np.abs(eigenvalues))      # largest absolute value first

    print(f"  {'eigenvalue':>22}{'|lambda|':>12}   check")
    for position, i in enumerate(order):
        value = eigenvalues[i]
        modulus = abs(value)
        if position == 0:
            note = "<- largest; should be 1"
        else:
            note = f"|lambda| <= {alpha}: {modulus <= alpha + 1e-12}"
        shown = f"{value.real:.6f}" if abs(value.imag) < 1e-12 else f"{value:.6f}"
        print(f"  {shown:>22}{modulus:>12.6f}   {note}")

    dominant = abs(eigenvalues[order[0]])
    others = np.abs(np.delete(eigenvalues, order[0]))

    assert abs(eigenvalues[order[0]] - 1.0) < 1e-10, "dominant eigenvalue is not 1"
    assert dominant >= others.max() - 1e-12, "1 is not the largest in absolute value"
    assert others.max() <= alpha + 1e-10, "some |lambda| exceeds alpha"

    second = others.max()
    print(f"\n  Largest |lambda| = {dominant:.10f}  -> equal to 1, as the theory says")
    print(f"  Largest of the rest, |lambda_2| = {second:.10f}")
    print(f"  This is no bigger than alpha = {alpha}, as the theory guarantees.")
    print(f"\n  The power method converges at a rate of |lambda_2|, so at this alpha it")
    print(f"  shrinks the error by about {second:.3f} every iteration.  Note that |lambda_2|")
    print(f"  is strictly smaller than alpha here, so the method does better than the")
    print(f"  worst case the theory allows.  The relation behind this is")
    print(f"  |lambda_2(G)| = alpha * |lambda_2(H)|, which we can check:")
    lambda_H = np.sort(np.abs(np.linalg.eigvals(H)))[::-1]
    print(f"    |lambda_2(H)| = {lambda_H[1]:.6f}   ->   "
          f"{alpha} * {lambda_H[1]:.6f} = {alpha * lambda_H[1]:.6f}  "
          f"(= |lambda_2| above: "
          f"{np.isclose(alpha * lambda_H[1], second, atol=1e-9)})")

    # ---- 3. two ways to compute PageRank ---------------------------------
    section("3. PAGERANK BY TWO INDEPENDENT METHODS")

    r_power, history = power_method(G, tol=1e-10, max_iter=1000)
    iterations = len(history) - 1
    r_eigen = eigen_pagerank(G)

    print(f"Power method   ({iterations} iterations):  "
          f"{format_vector(r_power, pages)}")
    print(f"Eigenvector     (eig of G)              :  "
          f"{format_vector(r_eigen, pages)}")

    difference = np.abs(r_power - r_eigen).max()
    print(f"\nLargest difference between the two answers: {difference:.3e}")
    assert np.allclose(r_power, r_eigen, atol=1e-8), "the two methods disagree"
    print("The two methods agree, so iterating and solving r = G r give the same")
    print("vector -- the power method is just a cheap way of finding the eigenvector.")

    residual = G @ r_eigen - r_eigen
    print(f"\nCheck G @ r = r:  largest |(G r - r)| = {np.abs(residual).max():.3e}")
    assert np.abs(residual).max() < 1e-12, "G r is not equal to r"
    print("Confirmed: r is an eigenvector of G with eigenvalue 1, and its entries")
    print(f"sum to {r_eigen.sum():.10f}.")

    # ---- 4. the ranking --------------------------------------------------
    section("4. FINAL RANKING")
    print_ranking(r_eigen, pages,
                  "Pages in order of importance:")
    print("\nPage 1 comes first because three pages link to it, including page 3,")
    print("which has no other outlink and so passes on all of its own importance.")

    # ---- 5. the iteration table ------------------------------------------
    section("5. ITERATION TABLE (first 10 iterations)")

    csv_path = OUT / "iterations.csv"
    n_rows = min(11, len(history))     # iteration 0 is the uniform starting vector
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration"] + [f"page_{p}" for p in pages])
        for k in range(n_rows):
            writer.writerow([k] + [f"{value:.12f}" for value in history[k]])

    print(f"\n{'iteration':>10}" + "".join(f"{'page ' + str(p):>16}" for p in pages))
    print("-" * (10 + 16 * n))
    for k in range(n_rows):
        label = f"{k}" if k > 0 else "0 (start)"
        print(f"{label:>10}" + "".join(f"{value:>16.10f}" for value in history[k]))

    print(f"\nIteration 0 is the uniform starting vector (1/{n} for every page).")
    print(f"Saved to {csv_path.relative_to(OUT.parent)}")

    return {
        "pages": pages, "H": H, "G": G, "r": r_eigen,
        "history": history, "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# 8.  How the damping factor changes things
# ---------------------------------------------------------------------------

def compare_alphas(links, alphas, tol=1e-10, max_iter=20000):
    section("8. COMPARING DIFFERENT DAMPING FACTORS ALPHA")

    pages = page_order(links)
    H = build_link_matrix(links)

    print(f"\nalpha controls how much of the score follows links ({alphas[0]:g} = little,")
    print(f"{alphas[-1]:g} = almost all).  A larger alpha is more faithful to the link")
    print("structure but converges more slowly.\n")

    results = {"alpha": [], "iterations": [], "errors": [], "ranking": [],
               "rates": [], "lambda2": []}

    print(f"  {'alpha':<8}{'|lambda_2(G)|':>15}{'iterations':>12}"
          f"{'converged?':>12}   ranking (best first)")
    print("  " + "-" * 78)

    for alpha in alphas:
        G = google_matrix(H, alpha=alpha)
        r, history = power_method(G, tol=tol, max_iter=max_iter)
        r_true = eigen_pagerank(G)
        iterations = len(history) - 1
        converged = np.abs(history[-1] - history[-2]).sum() < tol

        # The second-largest |eigenvalue| sets the convergence rate.
        lambda2 = float(np.sort(np.abs(np.linalg.eigvals(G)))[::-1][1])
        errors = np.abs(history - r_true).sum(axis=1)

        results["alpha"].append(alpha)
        results["iterations"].append(iterations)
        results["errors"].append(errors)          # raw; clipped when plotted
        results["rates"].append(observed_rate(errors))
        results["lambda2"].append(lambda2)
        ranking = [page for page, _ in rank_pages(r, pages)]
        results["ranking"].append(ranking)

        print(f"  {alpha:<8}{lambda2:>15.6f}{iterations:>12}{str(converged):>12}   "
              f"{' > '.join(str(p) for p in ranking)}")

    print(f"\n  tolerance used: {tol:g}, maximum {max_iter:,} iterations\n")

    # The scores themselves, side by side.
    header = f"  {'page':<8}" + "".join(f"{'alpha = ' + format(a, 'g'):>14}" for a in alphas)
    print(header)
    print("  " + "-" * (8 + 14 * len(alphas)))
    score_table = []
    for alpha in alphas:
        G = google_matrix(H, alpha=alpha)
        score_table.append(eigen_pagerank(G))
    for i, page in enumerate(pages):
        print(f"  {page:<8}" + "".join(f"{scores[i]:>14.6f}" for scores in score_table))

    print("\n  Larger alpha barely changes the Page 1 > 3 > 4 > 2 ordering here, but it")
    print("  does shift the scores: with more link-following the differences between")
    print("  pages get sharper, because teleporting is what flattens them out.")

    lambda_H = float(np.sort(np.abs(np.linalg.eigvals(H)))[::-1][1])
    print("\n  Why so few extra iterations for alpha = 0.99?  The convergence rate is")
    print("  |lambda_2(G)| = alpha * |lambda_2(H)|, and for this link graph")
    print(f"  |lambda_2(H)| = {lambda_H:.4f}.  So at alpha = 0.99 the true rate is only")
    print(f"  {results['lambda2'][-1]:.4f} (measured from the iterations themselves: "
          f"{results['rates'][-1]:.4f}).")
    print("  alpha is a bound on the rate, not the rate itself.  (On a graph whose")
    print("  second eigenvalue is close to 1, a large alpha really does crawl.)")
    print("\n  The measured rates, for comparison with |lambda_2|:")
    for alpha, exact, measured in zip(results["alpha"], results["lambda2"],
                                      results["rates"]):
        print(f"    alpha = {alpha:<6g} |lambda_2| = {exact:.6f}   "
              f"measured {measured:.6f}   (difference {abs(exact - measured):.1e})")

    path = OUT / "alpha_comparison.png"
    save(make_alpha_comparison_figure(results), path)
    print(f"\nSaved to {path.relative_to(OUT.parent)}")

    return results


# ---------------------------------------------------------------------------
# 9.  A bigger, random example
# ---------------------------------------------------------------------------

def run_random_example(n=20, out_degree=3, alpha=0.85, seed=42):
    section(f"9. A RANDOM {n}-PAGE EXAMPLE")

    links = random_links(n, out_degree, seed=seed)
    pages = page_order(links)
    H = build_link_matrix(links)
    G = google_matrix(H, alpha=alpha)

    print(f"\n{n} pages, each linking to {out_degree} random others "
          f"(seed = {seed}, so this is reproducible).")

    r_power, history = power_method(G, tol=1e-10)
    r_eigen = eigen_pagerank(G)

    print(f"  power method : {len(history) - 1} iterations")
    print(f"  agrees with the eigenvector method to "
          f"{np.abs(r_power - r_eigen).max():.2e}")

    assert np.allclose(r_power, r_eigen, atol=1e-8)

    print("\n  The ten most important pages:")
    print(f"  {'rank':<6}{'page':<8}{'score':>12}{'links in':>10}{'links out':>11}")
    in_degree = {page: 0 for page in pages}
    for targets in links.values():
        for target in targets:
            in_degree[target] += 1
    for position, (page, score) in enumerate(rank_pages(r_eigen, pages)[:10], start=1):
        print(f"  {position:<6}{page:<8}{score:>12.6f}"
              f"{in_degree[page]:>10}{len(links[page]):>11}")

    print("\n  Every page has the same number of outlinks, so the scores come purely")
    print("  from the link pattern: pages with more links pointing at them win.")

    return links


def scaling_table(sizes, out_degree=3, alpha=0.85, seed=42):
    """Time both methods on larger graphs."""
    print(f"\n  {'pages':>7}{'power method':>15}{'iterations':>12}"
          f"{'eigendecomposition':>20}")
    print("  " + "-" * 54)

    for n in sizes:
        links = random_links(n, out_degree, seed=seed)
        G = google_matrix(build_link_matrix(links), alpha=alpha)

        start = time.perf_counter()
        r_power, history = power_method(G, tol=1e-10)
        power_time = time.perf_counter() - start

        start = time.perf_counter()
        r_eigen = eigen_pagerank(G)
        eigen_time = time.perf_counter() - start

        assert np.allclose(r_power, r_eigen, atol=1e-6)

        print(f"  {n:>7}{power_time * 1e3:>12.2f}ms{len(history) - 1:>12}"
              f"{eigen_time * 1e3:>17.2f}ms")

    print("\n  The power method only multiplies by G, so it stays fast however big the")
    print("  graph gets; the eigendecomposition costs O(n^3) and quickly becomes the")
    print("  bottleneck.  That is why real search engines iterate instead of solving.")


# ---------------------------------------------------------------------------
# 10.  The test
# ---------------------------------------------------------------------------

def verify_expected_result(r, pages, expected):
    """Check the 4-page answer against the value derived by hand."""
    print(f"\n  expected {np.array2string(np.array(expected), precision=3)}")
    print(f"  computed {np.array2string(r, precision=3)}")

    assert np.allclose(r, expected, atol=1e-3), (
        f"PageRank vector does not match the expected result:\n"
        f"  expected {expected}\n  computed {r}"
    )

    ranking = [page for page, _ in rank_pages(r, pages)]
    assert ranking == [1, 3, 4, 2], f"ranking is {ranking}, expected [1, 3, 4, 2]"

    print("  asserts passed: scores match and the ranking is 1 > 3 > 4 > 2")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    links = {1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}
    alpha = 0.85

    results = run_four_page_example(links, alpha)

    # ---- 6. the graph diagram --------------------------------------------
    section("6. GRAPH DIAGRAM")
    graph_path = OUT / "graph.png"
    save(
        make_graph_figure(
            links, results["r"], results["pages"],
            title="Link graph of the 4-page example\n"
                  "node size and shade both show the PageRank score",
        ),
        graph_path,
    )
    print(f"\nSaved to {graph_path.relative_to(OUT.parent)}")
    print("Node size (and shade) is proportional to the PageRank score, so page 1")
    print("is the biggest node, with page 2 the smallest.")

    # ---- 7. the convergence plot -----------------------------------------
    section("7. CONVERGENCE PLOT")
    convergence_path = OUT / "convergence.png"
    lambda2 = float(np.sort(np.abs(np.linalg.eigvals(results["G"])))[::-1][1])
    fig, rate = make_convergence_figure(results["history"], results["r"],
                                        alpha, lambda2)
    save(fig, convergence_path)
    print(f"\nSaved to {convergence_path.relative_to(OUT.parent)}")
    print(f"The power method needed {results['iterations']} iterations to reach "
          f"an error of 1e-10.")
    print(f"Measured from those iterations, the error is multiplied by {rate:.4f} each")
    print(f"step; the exact rate is |lambda_2| = {lambda2:.6f}.  The small gap between")
    print("them is expected: the error does not shrink smoothly, because |lambda_2| is")
    print("a complex pair here, so the error rotates as it shrinks.  A straight line")
    print("on a log scale is the signature of geometric convergence.")

    compare_alphas(links, alphas=[0.5, 0.85, 0.99])

    run_random_example(n=20, out_degree=3)

    section("SCALING: BOTH METHODS ON LARGER GRAPHS")
    scaling_table(sizes=[20, 100, 400, 1600])

    # ---- dangling pages ---------------------------------------------------
    section("CHECK: DANGLING PAGES")
    dangling = {1: [2], 2: [1], 3: [1, 2], 4: []}      # page 4 links nowhere
    H = build_link_matrix(dangling)
    pages = page_order(dangling)
    print(f"\nlinks = {dangling}   (page 4 has no outlinks)\n")
    print("Its column is filled with 1/n instead of zeros:")
    print("  " + "  ".join(f"page {p}: {H[i, 3]:.4f}" for i, p in enumerate(pages)))
    assert np.allclose(H[:, 3], 1.0 / len(pages))
    assert is_column_stochastic(H), "H is not column-stochastic"
    print("H is still column-stochastic (no probability leaks away).  assert passed.")

    # ---- the test ---------------------------------------------------------
    section("TEST AGAINST THE KNOWN RESULT")
    verify_expected_result(results["r"], results["pages"],
                           expected=[0.368, 0.142, 0.288, 0.202])

    section("DONE")
    print(f"\nAll checks passed.  Outputs written to {OUT.name}/:")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
