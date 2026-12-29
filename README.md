## Author

Tauqeer, B.Tech CSE (AI & ML), PES University

# Matrix Eigenvalues and the Google PageRank Algorithm

A college maths project showing that Google's PageRank is really an eigenvector problem. Everything is built from scratch with NumPy: the link matrix, the Google matrix, an iterative solver (the power method) and a direct eigenvector solver. Matplotlib draws the figures, NetworkX draws the link graph, and a Streamlit app lets you edit the link graph and watch the answer change.

![Convergence plot](outputs/convergence.png)

Works on **Windows, macOS and Linux**.

---

## Quick start

### 1. Install Python

You need Python 3 (developed and tested on Python 3.14; any recent Python 3 should work).

|             | How to check                                       | How to install                                                                                                 |
| ----------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **Windows** | `python --version` in Command Prompt or PowerShell | Download from [python.org](https://www.python.org/downloads/). **Tick "Add Python to PATH"** in the installer. |
| **macOS**   | `python3 --version` in Terminal                    | Download from [python.org](https://www.python.org/downloads/) or run `brew install python`                     |

### 2. Get the code

```bash
git clone https://github.com/tauqeerahmed26/pagerank-eigenvalues.git
cd pagerank-eigenvalues
```

No git? Click the green **Code** button on GitHub, choose **Download ZIP**, unzip it, and open a terminal inside the folder.

### 3. Create a virtual environment and install the libraries

**macOS / Linux (Terminal):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt):**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **PowerShell error about "running scripts is disabled"?** Run this once, then activate again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

When the environment is active you will see `(.venv)` at the start of your prompt. Type `deactivate` to leave it.

### 4. Run it

The commands below are the same on every system. On Windows use `python`, on macOS use `python3` (inside the activated virtual environment, plain `python` works on both).

| What            | Command                |
| --------------- | ---------------------- |
| Written report  | `python main.py`       |
| Interactive app | `streamlit run app.py` |
| Tests           | `pytest`               |

---

## The written report

```bash
python main.py
```

Prints every result as it goes (the matrices, the eigenvalues, both PageRank vectors, the rankings and all the checks) and writes four files into `outputs/`:

| File                   | What it shows                                             |
| ---------------------- | --------------------------------------------------------- |
| `iterations.csv`       | the PageRank vector after each of the first 10 iterations |
| `graph.png`            | the link graph, with node size proportional to PageRank   |
| `convergence.png`      | error against iteration, on a log scale                   |
| `alpha_comparison.png` | how the damping factor α changes the answer and the speed |

## The interactive app

```bash
streamlit run app.py
```

This opens a page in your browser at <http://localhost:8501> where you can:

- **edit the link dictionary** in a text box. Type any pages and links you like; if you make a mistake it tells you what is wrong rather than crashing;
- load a built-in example: the 4-page example, a page with no outlinks, or a random 20-page graph;
- **drag the α slider** between 0.1 and 0.99 and watch the scores, the graph and the convergence plot update;
- see the same checks the report prints, plus the matrices _H_ and _G_ and the iteration table (in the expanders).

The app contains no mathematics of its own. It calls the same `pagerank.py` functions and draws with the same `plots.py` code as `main.py`, so the two can never disagree.

To stop the app, press `Ctrl + C` in the terminal.

## The tests

```bash
pytest
```

You can also run each file on its own: `python test_pagerank.py` and `python test_app.py`.

---

## Troubleshooting

| Problem                               | Fix                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------- |
| `python` or `pip` not found (Windows) | Reinstall Python and tick **Add Python to PATH**, or try `py` instead of `python` |
| `python` not found (macOS)            | Use `python3` and `pip3`, or activate the virtual environment first               |
| `streamlit` not found                 | The virtual environment isn't active. Activate it again (step 3)                  |
| Error mentioning `width="stretch"`    | Your Streamlit is too old. Run `pip install --upgrade streamlit`                  |
| Browser doesn't open                  | Go to <http://localhost:8501> manually                                            |

---

## The mathematics

### 1. Scores that depend on each other

Give every page a score $r_i \ge 0$, scaled so that all the scores add up to 1. A page's score is the total importance passed to it by the pages that link to it. Each page shares its own score equally among its outlinks:

$$r_i = \sum_{j \to i} \frac{r_j}{\text{outdeg}(j)}$$

This is circular (page 1's score depends on page 3's, which depends on page 1's), which is exactly why it is a matrix problem.

### 2. The link matrix H

Define $H$ by

```math
H_{ij} = \begin{cases} 1/\text{outdeg}(j) & \text{if page } j \text{ links to page } i \\ 0 & \text{otherwise} \end{cases}
```

Column $j$ describes what page $j$ does with its links, so **every column sums to 1**. A matrix with that property is called _column-stochastic_, and it maps probability vectors to probability vectors.

The equations above then read $r = Hr$, or

$$Hr = 1 \cdot r$$

so **r is an eigenvector of H with eigenvalue 1**. Every column-stochastic matrix has 1 as an eigenvalue (multiply by the all-ones row vector to see it).

For the four-page example, with links $\{1 \to 2,3,4;\; 2 \to 3,4;\; 3 \to 1;\; 4 \to 1,3\}$:

```math
H = \begin{pmatrix}
0 & 0 & 1 & 1/2 \\
1/3 & 0 & 0 & 0 \\
1/3 & 1/2 & 0 & 1/2 \\
1/3 & 1/2 & 0 & 0
\end{pmatrix}
```

The first column is $1/3$ in three places because page 1 has three outlinks; the third column is a single 1 because page 3 links only to page 1.

### 3. Dangling pages

A page with no outlinks would give a column of all zeros. Then $H$ is no longer stochastic and probability leaks out of the system. The fix used here is to replace that column with $1/n$ everywhere: a dangling page is treated as if it linked to every page equally.

### 4. Two problems, and the damping factor

Even after fixing dangling pages, the eigenvector for eigenvalue 1 need not be unique, because a disconnected link graph can have several. Google's answer is the **damping factor** $\alpha$ (usually 0.85). The random surfer follows a link with probability $\alpha$, and with probability $1-\alpha$ jumps to a completely random page:

$$G = \alpha H + \frac{1-\alpha}{n}\,\mathbf{1}\mathbf{1}^T$$

$G$ is called the **Google matrix**. It is still column-stochastic, and every entry satisfies

$$G_{ij} \ge \frac{1-\alpha}{n} > 0,$$

so $G$ is a _positive_ matrix. The **Perron–Frobenius theorem** then guarantees that $G$ has a largest eigenvalue which is real, positive and simple, and whose eigenvector has all entries strictly positive. That eigenvalue is 1, so the PageRank vector is unique and positive.

### 5. The eigenvalue bound, and why the power method works

The teleport part of $G$ only affects the $\mathbf{1}$ direction, so on the remaining subspace $G$ acts like $\alpha H$. That gives

$$|\lambda_2(G)| = \alpha\,|\lambda_2(H)| \le \alpha$$

Start with any vector and keep multiplying by $G$. The component along the eigenvalue-1 eigenvector stays, but every other component shrinks by at least a factor of $\alpha$ each step. So the sequence

$$r_{k+1} = G\,r_k$$

converges to the PageRank vector, and the **error shrinks by a factor of about $|\lambda_2|$ per iteration**. On a log scale that is a straight line, which is what `convergence.png` shows.

Two consequences:

- The smaller $\alpha$ is, the faster it converges, but the less the answer reflects the actual link structure.
- The bound is $\alpha$, but the real rate is $\alpha|\lambda_2(H)|$, which can be much smaller. In the four-page example $|\lambda_2(H)| \approx 0.547$, so at $\alpha = 0.99$ the true rate is about $0.541$, nowhere near $0.99$.

### 6. Solving it the direct way

For a small graph you can hand the matrix to `numpy.linalg.eig`, find the eigenvector whose eigenvalue is 1, and normalise it to sum to 1. `eigen_pagerank` does this, and `main.py` checks that both methods give the same vector.

The power method wins in practice because it needs one matrix–vector product per iteration ($O(n^2)$ dense, far less sparse), while an eigendecomposition costs $O(n^3)$. Real web graphs have billions of pages, so nobody factorises them; they iterate.

---

## Expected result

For the four-page example at $\alpha = 0.85$:

$$r \approx (0.368,\; 0.142,\; 0.288,\; 0.202)$$

so the ranking is **Page 1 > Page 3 > Page 4 > Page 2**. Page 1 wins because three pages link to it, including page 3, which has only one outlink and so hands over all of its own importance. Page 2 loses because only page 1 links to it, and page 1 splits its vote three ways.

---

## Project structure

| File                              | What it is                                                                    |
| --------------------------------- | ----------------------------------------------------------------------------- |
| `pagerank.py`                     | the mathematics: link matrix, Google matrix, power method, eigenvector method |
| `plots.py`                        | the three figures, shared by the report and the app                           |
| `main.py`                         | the command-line report; writes everything to `outputs/`                      |
| `app.py`                          | the Streamlit app                                                             |
| `.streamlit/config.toml`          | the app's colours, matched to the figures                                     |
| `test_pagerank.py`, `test_app.py` | the tests                                                                     |
| `outputs/`                        | generated figures and iteration data                                          |
| `requirements.txt`                | Python dependencies                                                           |

### Functions in `pagerank.py`

| Function                            | What it does                                                                |
| ----------------------------------- | --------------------------------------------------------------------------- |
| `build_link_matrix(links)`          | builds the column-stochastic $H$, giving dangling pages a uniform column    |
| `google_matrix(H, alpha=0.85)`      | returns $\alpha H + \frac{1-\alpha}{n}\mathbf{1}\mathbf{1}^T$               |
| `power_method(G, tol, max_iter)`    | iterates $r \mapsto Gr$; returns the final vector **and** every iterate     |
| `eigen_pagerank(G)`                 | uses `np.linalg.eig`, picks the eigenvector for eigenvalue 1, normalises it |
| `page_order(links)`                 | the fixed page ordering used for every row and column                       |
| `rank_pages(r, pages)`              | sorts pages from most to least important                                    |
| `random_links(n, out_degree, seed)` | builds a random link dictionary for bigger examples                         |

### Notes on the numbers

- Floating-point arithmetic means "1 is an eigenvalue" is really "1 to within about $10^{-15}$", so the code compares with tolerances rather than `==`.
- The power method renormalises $r$ to sum to 1 after each step. In exact arithmetic this changes nothing, but it stops rounding errors accumulating.

---

## References

- Brin, S. and Page, L. (1998). _The Anatomy of a Large-Scale Hypertextual Web Search Engine._ Computer Networks and ISDN Systems, 30(1–7), 107–117.
- Langville, A. N. and Meyer, C. D. (2006). _Google's PageRank and Beyond: The Science of Search Engine Rankings._ Princeton University Press.

## Author

Tauqeer, B.Tech CSE (AI & ML), PES University
