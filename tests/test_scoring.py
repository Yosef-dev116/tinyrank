"""Golden values for the two scoring functions.

The numbers come from docs/HOW_BM25_WORKS.md. The corpus there has N = 3
documents with lengths 4, 6 and 8, so the average length is 6.
Defaults used below: k1 = 1.5, b = 0.75.
"""

import math

import pytest

from tinyrank.scoring import idf, term_score

K1, B = 1.5, 0.75


# ---- idf: ln(1 + (N - n + 0.5) / (n + 0.5)) ----------------------------------


def test_idf_term_in_one_of_three_docs():
    # ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 2.5/1.5) = ln(8/3)
    assert idf(3, 1) == pytest.approx(math.log(8 / 3))
    assert idf(3, 1) == pytest.approx(0.980829, abs=1e-6)


def test_idf_term_in_two_of_three_docs():
    # ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1 + 1.5/2.5) = ln(1.6)
    assert idf(3, 2) == pytest.approx(0.470004, abs=1e-6)


def test_idf_term_in_every_doc_is_small_but_positive():
    # ln(1 + (3 - 3 + 0.5) / (3 + 0.5)) = ln(1 + 0.5/3.5) = ln(8/7)
    assert idf(3, 3) == pytest.approx(0.133531, abs=1e-6)


def test_idf_is_never_negative():
    for n_docs in range(1, 40):
        for doc_freq in range(1, n_docs + 1):
            assert idf(n_docs, doc_freq) > 0


def test_rarer_term_has_higher_idf():
    values = [idf(100, df) for df in (1, 5, 20, 60, 100)]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


# ---- term_score, with idf_value = 1 so only the fraction is tested ------------


def test_average_length_doc_with_tf_1_scores_exactly_idf():
    # 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1)) = 2.5 / 2.5 = 1
    assert term_score(1, 6, 6.0, 1.0, K1, B) == pytest.approx(1.0)
    assert term_score(1, 6, 6.0, 0.47, K1, B) == pytest.approx(0.47)


def test_tf_2_average_length():
    # 2 * 2.5 / (2 + 1.5 * 1) = 5 / 3.5
    assert term_score(2, 6, 6.0, 1.0, K1, B) == pytest.approx(5 / 3.5)


def test_short_doc_tf_1():
    # doc_len 4, avg 6: norm = 1.5 * (0.25 + 0.75 * 4/6) = 1.5 * 0.75 = 1.125
    # 2.5 / (1 + 1.125) = 2.5 / 2.125 = 1.176471
    assert term_score(1, 4, 6.0, 1.0, K1, B) == pytest.approx(1.176471, abs=1e-6)


def test_long_doc_tf_2():
    # doc_len 8, avg 6: norm = 1.5 * (0.25 + 0.75 * 8/6) = 1.5 * 1.25 = 1.875
    # 5 / (2 + 1.875) = 5 / 3.875 = 1.290323
    assert term_score(2, 8, 6.0, 1.0, K1, B) == pytest.approx(1.290323, abs=1e-6)


def test_idf_multiplies_the_result():
    assert term_score(2, 8, 6.0, 0.47, K1, B) == pytest.approx(0.47 * 1.290323, abs=1e-6)


# ---- properties ------------------------------------------------------------


def test_score_rises_with_tf_but_saturates():
    scores = [term_score(tf, 6, 6.0, 1.0, K1, B) for tf in range(1, 200)]
    assert scores == sorted(scores)
    gains = [b - a for a, b in zip(scores, scores[1:])]
    assert gains == sorted(gains, reverse=True)  # each extra copy helps less
    assert scores[-1] < K1 + 1  # never passes the ceiling idf * (k1 + 1)


def test_longer_doc_scores_lower_for_same_tf_when_b_positive():
    short = term_score(2, 4, 6.0, 1.0, K1, B)
    long = term_score(2, 12, 6.0, 1.0, K1, B)
    assert short > long


def test_b_zero_ignores_length():
    short = term_score(2, 4, 6.0, 1.0, K1, 0.0)
    long = term_score(2, 400, 6.0, 1.0, K1, 0.0)
    assert short == pytest.approx(long)
    # 2 * 2.5 / (2 + 1.5) = 5 / 3.5
    assert short == pytest.approx(5 / 3.5)


def test_k1_zero_only_cares_whether_the_term_is_present():
    assert term_score(1, 6, 6.0, 1.0, 0.0, B) == pytest.approx(1.0)
    assert term_score(50, 6, 6.0, 1.0, 0.0, B) == pytest.approx(1.0)
