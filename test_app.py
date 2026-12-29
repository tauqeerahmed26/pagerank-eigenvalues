"""
Tests for app.py -- run with either

    python test_app.py     (no extra packages needed)
    pytest test_app.py     (if you have pytest)

These use Streamlit's own AppTest harness, which runs app.py from top to bottom
without a browser and lets us inspect what the page would show: the metrics, the
tables, the warnings, and any exception the script raised.

The parsing tests at the end need no Streamlit at all.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import format_links, parse_links
from pagerank import page_order, power_method, build_link_matrix, google_matrix

APP = str(Path(__file__).resolve().parent / "app.py")

FOUR_PAGE = "{1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}"


def fresh():
    """Start the app and let it settle on its default state."""
    return AppTest.from_file(APP, default_timeout=120).run()


def metrics(at):
    return {metric.label: metric.value for metric in at.metric}


# ---------------------------------------------------------------------------
# It runs
# ---------------------------------------------------------------------------

def test_app_runs_without_errors():
    at = fresh()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error


def test_default_example_matches_the_command_line_result():
    # The same four numbers main.py prints.
    at = fresh()
    values = metrics(at)
    assert values["Pages"] == "4"
    assert values["|lambda_2(G)|"] == "0.4647"
    assert int(values["Iterations"]) > 0


def test_app_reports_its_checks_passed():
    at = fresh()
    assert len(at.success) == 1
    message = at.success[0].value
    assert "column of H sums to 1 (True)" in message, message
    assert "agree" in message, message
    assert "scores sum to 1.0" in message, message


def test_ranking_table_is_sorted_correctly():
    at = fresh()
    table = at.dataframe[0].value
    assert list(table["Page"]) == ["1", "3", "4", "2"]
    assert list(table["Rank"]) == [1, 2, 3, 4]
    # Scores must fall as the rank rises.
    scores = list(table["PageRank"])
    assert scores == sorted(scores, reverse=True)
    assert abs(scores[0] - 0.368151) < 1e-5


# ---------------------------------------------------------------------------
# The controls
# ---------------------------------------------------------------------------

def test_alpha_slider_changes_the_answer():
    at = fresh()
    at.slider[0].set_value(0.5).run()
    assert not at.exception
    assert metrics(at)["|lambda_2(G)|"] == "0.2734"

    scores = list(at.dataframe[0].value["PageRank"])
    # At alpha = 0.5 the scores are pulled towards uniform (0.25 each), so the
    # top score is lower than at alpha = 0.85.
    assert 0.25 < scores[0] < 0.368151


def test_slider_covers_the_full_range():
    at = fresh()
    slider = at.slider[0]
    assert slider.min == 0.1
    assert slider.max == 0.99

    at.slider[0].set_value(0.1).run()
    assert not at.exception
    at.slider[0].set_value(0.99).run()
    assert not at.exception


def test_dangling_page_is_explained():
    at = fresh()
    at.button[1].click().run()          # the "Dangling" preset
    assert not at.exception
    notes = " ".join(info.value for info in at.info)
    assert "no outlinks" in notes
    assert "uniform column" in notes


def test_random_twenty_page_preset():
    at = fresh()
    at.button[2].click().run()          # the "Random 20" preset
    assert not at.exception
    assert metrics(at)["Pages"] == "20"
    assert len(at.dataframe[0].value) == 20


def test_iteration_limit_is_reported():
    at = fresh()
    at.number_input[0].set_value(10).run()
    assert not at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "iteration limit" in warnings


# ---------------------------------------------------------------------------
# Bad input is explained, never a traceback
# ---------------------------------------------------------------------------

def test_unclosed_bracket_is_reported():
    at = fresh()
    at.text_area[0].set_value("{1: [2, 3").run()
    assert not at.exception
    assert "not valid Python" in at.error[0].value


def test_value_that_is_not_a_dict():
    at = fresh()
    at.text_area[0].set_value("[1, 2, 3]").run()
    assert not at.exception
    assert "Expected a dict" in at.error[0].value


def test_page_mapped_to_something_that_is_not_a_list():
    at = fresh()
    at.text_area[0].set_value("{1: 2, 2: [1]}").run()
    assert not at.exception
    assert "should map" in at.error[0].value


def test_mixed_page_labels_are_rejected():
    at = fresh()
    at.text_area[0].set_value("{1: [2], 'a': [1]}").run()
    assert not at.exception
    assert "same kind" in at.error[0].value


def test_empty_dict_is_a_warning_not_a_crash():
    at = fresh()
    at.text_area[0].set_value("{}").run()
    assert not at.exception
    assert "no pages to rank" in at.warning[0].value


# ---------------------------------------------------------------------------
# Parsing, without Streamlit
# ---------------------------------------------------------------------------

def test_parse_links_accepts_lists_tuples_and_sets():
    assert parse_links("{1: [2], 2: [1]}") == {1: [2], 2: [1]}
    assert parse_links("{1: (2,), 2: [1]}") == {1: [2], 2: [1]}
    assert parse_links("{'a': {'b'}, 'b': ['a']}") == {"a": ["b"], "b": ["a"]}


def test_parse_links_allows_dangling_and_aimless_pages():
    # A page with no outlinks, and a page that is only ever linked to.
    assert parse_links("{1: [2], 2: [], 3: [1]}") == {1: [2], 2: [], 3: [1]}
    assert parse_links("{1: [2]}") == {1: [2]}
    # The target page becomes a page of the graph even though it is not a key.
    assert page_order(parse_links("{1: [2]}")) == [1, 2]


def test_format_links_round_trips():
    links = {1: [2, 3, 4], 2: [3, 4], 3: [1], 4: [1, 3]}
    assert parse_links(format_links(links)) == links


def test_app_scores_match_a_direct_calculation():
    # The app must not invent its own arithmetic: check its table against
    # pagerank.py called directly.
    at = fresh()
    alpha = 0.85
    links = parse_links(FOUR_PAGE)
    pages = page_order(links)
    G = google_matrix(build_link_matrix(links), alpha=alpha)
    r, _ = power_method(G, tol=1e-12)

    # The two methods agree to about 1e-12, so allow for that.
    table = at.dataframe[0].value
    for row in table.itertuples():
        index = pages.index(int(row.Page))
        assert abs(row.PageRank - r[index]) < 1e-9, row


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
    print(f"{failures} of {len(tests)} tests failed" if failures
          else f"All {len(tests)} tests passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
