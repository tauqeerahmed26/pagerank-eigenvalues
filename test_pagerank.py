"""
Tests for pagerank.py -- run with either

    python test_pagerank.py     (no extra packages needed)
    pytest test_pagerank.py     (if you have pytest)

Every test states what it is checking and why, so the file doubles as a
checklist of the properties the maths is supposed to have.
"""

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

# The example used throughout the project.
LINKS = {1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}
ALPHA = 0.85

# The result worked out by hand for that example.
EXPECTED = np.array([0.368, 0.142, 0.288, 0.202])


def test_page_order_is_sorted():
    assert page_order(LINKS) == [1, 2, 3, 4]
    # A page that only ever appears as a target still counts as a page.
    assert page_order({1: [5], 2: [1]}) == [1, 2, 5]


def test_link_matrix_is_column_stochastic():
    # Every column is a probability distribution over where a surfer goes next.
    H = build_link_matrix(LINKS)
    assert H.shape == (4, 4)
    assert np.allclose(H.sum(axis=0), 1.0)
    assert np.all(H >= 0)


def test_link_matrix_columns():
    # Column 3: page 3 links only to page 1, so all of its importance goes there.
    H = build_link_matrix(LINKS)
    assert np.allclose(H[:, 2], [1.0, 0.0, 0.0, 0.0])
    # Column 1: page 1 splits its importance three ways.
    assert np.allclose(H[:, 0], [0.0, 1 / 3, 1 / 3, 1 / 3])
    # Column 2: two outlinks, so 1/2 each.
    assert np.allclose(H[:, 1], [0.0, 0.0, 0.5, 0.5])


def test_dangling_page_gets_uniform_column():
    # Page 3 has no outlinks.  Without a fix its column would be all zeros and
    # H would not be stochastic, so probability would leak out of the system.
    dangling = {1: [2], 2: [1], 3: [1, 2], 4: []}
    H = build_link_matrix(dangling)
    assert np.allclose(H[:, 3], 0.25)                     # page 4 is dangling
    assert np.allclose(H[:, 2], [0.5, 0.5, 0.0, 0.0])     # page 3 is not: 2 outlinks
    assert is_column_stochastic(H)


def test_google_matrix_is_stochastic_and_positive():
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    assert is_column_stochastic(G)
    # Every entry is at least (1 - alpha)/n > 0.  That positivity is what makes
    # the PageRank vector unique (Perron-Frobenius).
    assert G.min() >= (1 - ALPHA) / 4 - 1e-15


def test_google_matrix_formula():
    H = build_link_matrix(LINKS)
    assert np.allclose(google_matrix(H, 0.85), 0.85 * H + 0.15 / 4)


def test_dominant_eigenvalue_is_one():
    for alpha in (0.5, 0.85, 0.99):
        G = google_matrix(build_link_matrix(LINKS), alpha=alpha)
        moduli = np.sort(np.abs(np.linalg.eigvals(G)))[::-1]
        assert abs(moduli[0] - 1.0) < 1e-10, "1 should be an eigenvalue"
        assert moduli[1] <= alpha + 1e-10, "other eigenvalues must satisfy |lambda| <= alpha"


def test_power_method_and_eigenvector_agree():
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    r_power, history = power_method(G, tol=1e-12)
    r_eigen = eigen_pagerank(G)

    assert np.allclose(r_power, r_eigen, atol=1e-9)
    assert len(history) > 1, "history should record the starting vector and every step"


def test_pagerank_vector_is_a_probability_distribution():
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    for r in (power_method(G)[0], eigen_pagerank(G)):
        assert np.allclose(r.sum(), 1.0)
        assert np.all(r > 0)


def test_pagerank_is_an_eigenvector():
    # The whole point: r = G r, i.e. r is the eigenvector for eigenvalue 1.
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    r = eigen_pagerank(G)
    assert np.allclose(G @ r, r, atol=1e-12)


def test_expected_result_and_ranking():
    # The headline result for the project.
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    r = eigen_pagerank(G)

    assert np.allclose(r, EXPECTED, atol=1e-3), f"got {r}"
    assert [page for page, _ in rank_pages(r, page_order(LINKS))] == [1, 3, 4, 2]


def test_history_matches_hand_iteration():
    # One step of the power method by hand, as a check on the iteration itself.
    # r1 = G r0 with r0 uniform.  Row 1 of G sums the "from" column entries
    # feeding page 1: 0.0375 + 0.0375 + 0.8875 + 0.4625 = 1.425, so 0.35625.
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    _, history = power_method(G, tol=1e-12)
    assert np.allclose(history[0], 0.25)
    assert np.allclose(history[1], [0.35625, 0.1083333333, 0.3208333333, 0.2145833333],
                       atol=1e-9)


def test_convergence_rate_is_second_eigenvalue():
    # The error should shrink by a factor of |lambda_2| each iteration.  The
    # rate is measured as a geometric mean over a window of iterations: the
    # error does not shrink smoothly (the second eigenvalue here is a complex
    # pair, so the error rotates as it shrinks), and at the very end of the run
    # it hits the rounding-error floor where ratios are pure noise.
    G = google_matrix(build_link_matrix(LINKS), alpha=ALPHA)
    r, history = power_method(G, tol=1e-14, max_iter=5000)
    errors = np.abs(history - r).sum(axis=1)
    errors = errors[errors > 0]

    inside = np.where((errors > 1e-12) & (errors < 1e-5))[0]
    first, last = inside[0], inside[-1]
    measured = (errors[last] / errors[first]) ** (1.0 / (last - first))

    lambda2 = np.sort(np.abs(np.linalg.eigvals(G)))[::-1][1]
    assert abs(measured - lambda2) < 2e-3, f"measured {measured}, |lambda_2| = {lambda2}"


def test_convergence_rate_scales_with_alpha():
    # |lambda_2(G)| = alpha * |lambda_2(H)|, which is why a larger alpha
    # converges more slowly but never more slowly than alpha itself.
    H = build_link_matrix(LINKS)
    lambda2_H = np.sort(np.abs(np.linalg.eigvals(H)))[::-1][1]

    previous = 0.0
    for alpha in (0.5, 0.85, 0.99):
        G = google_matrix(H, alpha=alpha)
        lambda2_G = np.sort(np.abs(np.linalg.eigvals(G)))[::-1][1]

        assert abs(lambda2_G - alpha * lambda2_H) < 1e-12
        assert lambda2_G <= alpha + 1e-12          # the bound always holds
        assert lambda2_G > previous                # and grows with alpha
        previous = lambda2_G


def test_random_links_are_valid():
    links = random_links(n=20, out_degree=3, seed=1)
    assert len(links) == 20
    for page, targets in links.items():
        assert len(targets) == 3
        assert len(set(targets)) == 3, "no duplicate links"
        assert page not in targets, "no self-links"
        assert all(1 <= t <= 20 for t in targets)


def test_larger_graph_matches_between_methods():
    links = random_links(n=20, out_degree=3, seed=42)
    G = google_matrix(build_link_matrix(links), alpha=ALPHA)
    r_power, _ = power_method(G, tol=1e-12)
    assert np.allclose(r_power, eigen_pagerank(G), atol=1e-9)


def test_alpha_zero_gives_uniform_scores():
    # With alpha = 0 the surfer always teleports, so every page is equal.
    G = google_matrix(build_link_matrix(LINKS), alpha=0.0)
    assert np.allclose(eigen_pagerank(G), 0.25)


def test_string_page_labels_work():
    links = {"home": ["about", "blog"], "about": ["home"], "blog": ["home", "about"]}
    H = build_link_matrix(links)
    assert is_column_stochastic(H)
    assert page_order(links) == ["about", "blog", "home"]


def _run_all():
    """Run every test function in this module and report the result."""
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]

    print(f"Running {len(tests)} tests\n")
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as error:
            failures += 1
            print(f"  FAIL  {name}\n        {error}")
        else:
            print(f"  ok    {name}")

    print()
    if failures:
        print(f"{failures} of {len(tests)} tests failed")
    else:
        print(f"All {len(tests)} tests passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
