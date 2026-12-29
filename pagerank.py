"""
Core routines for the PageRank algorithm.

The idea in one sentence
------------------------
PageRank gives every page a score r_i >= 0 with sum(r_i) = 1, defined so that

        r_i = sum over pages j that link to i of  ( r_j / outdeg(j) )

In words: a page is important if important pages link to it, and each page
shares its own importance equally among the pages it links to.

That equation is exactly an eigenvector equation.  Writing H for the matrix
with H[i, j] = 1/outdeg(j) when page j links to page i (and 0 otherwise),

        r = H r        i.e. H r = 1 * r

so r is an eigenvector of H with eigenvalue 1.  H is column-stochastic (every
column sums to 1), and 1 is always an eigenvalue of a column-stochastic matrix.

Two problems, and how the "Google matrix" fixes them
----------------------------------------------------
1. Dangling pages (no outlinks) would give an all-zero column, so H would not
   be stochastic and probability would leak away.  We give those columns a
   uniform 1/n instead: a dangling page is treated as linking to every page.
2. Even then, r need not be unique (a disconnected or periodic link graph can
   have several eigenvectors for eigenvalue 1).  Google's fix is the damping
   factor alpha: with probability alpha a surfer follows a link, and with
   probability 1 - alpha they teleport to a random page anywhere:

        G = alpha * H + (1 - alpha)/n * ones(n, n)

   Every entry of G is at least (1 - alpha)/n > 0, which makes G a positive
   matrix.  By the Perron-Frobenius theorem G then has a *unique* largest
   eigenvalue (namely 1) whose eigenvector has all entries strictly positive,
   so the PageRank vector is unique and positive.  The other eigenvalues of G
   all satisfy |lambda| <= alpha, which is what makes the power method converge.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Building the link matrix
# ---------------------------------------------------------------------------

def page_order(links):
    """Return the page labels in the fixed order used for every row/column.

    The order is simply the sorted list of every page that appears, either as
    a key (a page that has outlinks) or inside a list of targets (a page that
    is only ever linked to, so it has no outlinks of its own).
    """
    pages = set(links)
    for targets in links.values():
        pages.update(targets)
    return sorted(pages)


def build_link_matrix(links):
    """Build the column-stochastic link matrix H from a dictionary of links.

    Parameters
    ----------
    links : dict
        Maps a page to the list of pages it links to, e.g.
        {1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}.
        Page labels may be any hashable, sortable values (ints or strings).

    Returns
    -------
    H : numpy.ndarray, shape (n, n)
        H[i, j] = 1/outdeg(j) if page j links to page i, else 0.
        Column j therefore describes everything page j does, and every column
        sums to 1 -- the matrix is *column*-stochastic.

    Notes
    -----
    Dangling pages (pages with no outlinks) get a uniform column of 1/n, i.e.
    they are treated as linking to every page.  Duplicate links in a target
    list are counted only once.
    """
    pages = page_order(links)
    n = len(pages)
    if n == 0:
        return np.zeros((0, 0))

    # Position of each page in the matrix (row i and column i both = pages[i]).
    index = {page: i for i, page in enumerate(pages)}

    H = np.zeros((n, n))

    for page in pages:
        # sorted(set(...)) removes duplicate links and fixes a stable order.
        targets = sorted(set(links.get(page, [])))
        j = index[page]

        if len(targets) == 0:
            # Dangling page: spread its importance evenly over all pages.
            H[:, j] = 1.0 / n
        else:
            # Page j gives 1/outdeg(j) of its importance to each target.
            share = 1.0 / len(targets)
            for target in targets:
                H[index[target], j] = share

    return H


def is_column_stochastic(M, tol=1e-12):
    """True if every column of M sums to 1 (within tol) and M has no negatives."""
    if M.size == 0:
        return True
    return bool(np.all(M >= -tol) and np.allclose(M.sum(axis=0), 1.0, atol=tol))


# ---------------------------------------------------------------------------
# 2. The Google matrix
# ---------------------------------------------------------------------------

def google_matrix(H, alpha=0.85):
    """Return the Google matrix G = alpha * H + (1 - alpha)/n * ones(n, n).

    Parameters
    ----------
    H : numpy.ndarray, shape (n, n)
        The column-stochastic link matrix from build_link_matrix.
    alpha : float
        Damping factor in [0, 1): the probability that the random surfer
        follows a link instead of teleporting to a random page.  0.85 is the
        value used in the original Google paper.

    Returns
    -------
    G : numpy.ndarray, shape (n, n)
        Column-stochastic, and positive whenever alpha < 1.  Its largest
        eigenvalue is 1 and all the others have absolute value <= alpha.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")

    n = H.shape[0]
    if n == 0:
        return np.zeros((0, 0))

    # The second term is a matrix with the constant (1 - alpha)/n everywhere:
    # it is the "teleport" part, spreading 1 - alpha of the surfers uniformly.
    return alpha * H + (1.0 - alpha) / n * np.ones((n, n))


# ---------------------------------------------------------------------------
# 3. Solving for PageRank: the power method
# ---------------------------------------------------------------------------

def power_method(G, tol=1e-10, max_iter=1000):
    """Find the PageRank vector by repeatedly multiplying by G.

    Start from the uniform vector r0 = (1/n, ..., 1/n) and iterate

        r_{k+1} = G r_k

    Because every other eigenvalue of G has |lambda| <= alpha < 1, the
    components of r_k in those eigendirections shrink by a factor of at most
    alpha per step, and r_k converges to the eigenvector for eigenvalue 1.

    Parameters
    ----------
    G : numpy.ndarray, shape (n, n)
        The Google matrix.
    tol : float
        Stop when the change between two iterates, measured as the L1 norm
        sum(|r_{k+1} - r_k|), drops below this value.
    max_iter : int
        Safety limit on the number of iterations.

    Returns
    -------
    r : numpy.ndarray, shape (n,)
        The final PageRank vector (entries sum to 1).
    history : numpy.ndarray, shape (iterations + 1, n)
        Every iterate, starting with the initial uniform vector:
        history[0] is r0, history[k] is r after k iterations.
        The number of iterations actually performed is len(history) - 1,
        which equals max_iter if the tolerance was never reached.

    Notes
    -----
    Each iteration costs one matrix-vector product, O(n^2) work for a dense
    matrix.  In the real web the matrix is enormous but extremely sparse
    (about ten links per page), so one iteration is roughly O(n * outdeg) --
    which is why the power method, not an eigendecomposition, is used in
    practice.
    """
    n = G.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((1, 0))

    # Start from the uniform distribution: we have no reason yet to prefer
    # any page over any other.
    r = np.full(n, 1.0 / n)
    history = [r.copy()]

    for _ in range(max_iter):
        r_next = G @ r

        # G is column-stochastic, so r_next already sums to 1 in exact
        # arithmetic; renormalizing stops rounding errors accumulating.
        r_next = r_next / r_next.sum()

        history.append(r_next.copy())

        if np.abs(r_next - r).sum() < tol:
            r = r_next
            break

        r = r_next

    return r, np.array(history)


# ---------------------------------------------------------------------------
# 4. Solving for PageRank: the eigenvector method
# ---------------------------------------------------------------------------

def eigen_pagerank(G):
    """Find the PageRank vector as the eigenvector of G for eigenvalue 1.

    This solves r = G r directly instead of iterating.  np.linalg.eig returns
    all eigenvalues and eigenvectors; we pick the eigenvector whose eigenvalue
    is closest to 1, take its real part, fix its sign, and normalize it so the
    entries sum to 1 (an eigenvector is only defined up to a scale factor, and
    PageRank is the *probability* vector among all those multiples).

    Parameters
    ----------
    G : numpy.ndarray, shape (n, n)
        The Google matrix.

    Returns
    -------
    r : numpy.ndarray, shape (n,)
        The PageRank vector, all entries positive, summing to 1.

    Notes
    -----
    Cost is O(n^3), versus O(n^2) per iteration for the power method.  It is
    the right tool for small examples like this one, where it also gives us
    the whole spectrum at once and confirms the theory numerically.
    """
    if G.size == 0:
        return np.zeros(0)

    eigenvalues, eigenvectors = np.linalg.eig(G)

    # Which eigenvalue is 1?  (argmin of |lambda - 1| is more robust than
    # testing for exact equality, since eigenvalues are computed in floats.)
    k = int(np.argmin(np.abs(eigenvalues - 1.0)))

    v = eigenvectors[:, k]

    # In theory this eigenvector is real and positive (Perron-Frobenius), but
    # eig() works in complex arithmetic and may return tiny imaginary parts.
    v = np.real(v)

    # Normalize: an eigenvector can be scaled freely; we want the one that is
    # a probability distribution.  The sign is chosen so all entries are >= 0.
    if v.sum() < 0:
        v = -v

    return v / v.sum()


# ---------------------------------------------------------------------------
# Helpers used by main.py
# ---------------------------------------------------------------------------

def rank_pages(r, pages):
    """Return [(page, score), ...] sorted from most to least important."""
    order = np.argsort(r)[::-1]          # indices of r, largest first
    return [(pages[i], float(r[i])) for i in order]


def random_links(n, out_degree, seed=0):
    """Build a random link dictionary for n pages, each linking to out_degree others.

    Every page gets exactly `out_degree` distinct outlinks to other pages, so
    there are no dangling pages and no self-links.  `seed` makes the example
    reproducible.
    """
    rng = np.random.default_rng(seed)
    pages = list(range(1, n + 1))

    links = {}
    for page in pages:
        others = [p for p in pages if p != page]
        k = min(out_degree, len(others))
        targets = rng.choice(others, size=k, replace=False)
        links[page] = sorted(int(t) for t in targets)

    return links
