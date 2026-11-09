"""Self-check for exercises/scoring_exercise.py.

Run from the project root:   .venv/bin/pytest exercises/ -v

Every golden value has its arithmetic in a comment, so you can check it by hand.
Corpus used by the docs: N = 3 documents with lengths 4, 6, 8 (average 6).
Parameters: k1 = 1.5, b = 0.75.
"""

import math

import pytest

from scoring_exercise import idf, term_score

K1, B = 1.5, 0.75


# ---------------------------------------------------------------- idf golden values
#
# idf = ln(1 + (N - n + 0.5) / (n + 0.5))


def test_idf_term_in_1_of_3_docs():
    # N = 3, n = 1
    # (3 - 1 + 0.5) / (1 + 0.5) = 2.5 / 1.5 = 1.666667
    # ln(1 + 1.666667) = ln(2.666667) = 0.980829
    assert idf(3, 1) == pytest.approx(0.980829, abs=1e-6)


def test_idf_term_in_2_of_3_docs():
    # N = 3, n = 2
    # (3 - 2 + 0.5) / (2 + 0.5) = 1.5 / 2.5 = 0.6
    # ln(1 + 0.6) = ln(1.6) = 0.470004
    assert idf(3, 2) == pytest.approx(0.470004, abs=1e-6)


def test_idf_term_in_3_of_3_docs():
    # N = 3, n = 3
    # (3 - 3 + 0.5) / (3 + 0.5) = 0.5 / 3.5 = 0.142857
    # ln(1 + 0.142857) = ln(1.142857) = 0.133531
    assert idf(3, 3) == pytest.approx(0.133531, abs=1e-6)


def test_idf_larger_corpus():
    # N = 100, n = 10
    # (100 - 10 + 0.5) / (10 + 0.5) = 90.5 / 10.5 = 8.619048
    # ln(1 + 8.619048) = ln(9.619048) = 2.2637
    assert idf(100, 10) == pytest.approx(math.log(9.619048), abs=1e-5)
    assert idf(100, 10) == pytest.approx(2.2637, abs=1e-4)


# ---------------------------------------------------------- term_score golden values
#
# score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
# idf_value = 1.0 in most tests, so you only test the fraction.


def test_average_length_doc_tf_1_gives_exactly_idf():
    # doc_len / avg = 6 / 6 = 1
    # k1 * (1 - 0.75 + 0.75 * 1) = 1.5 * 1.0 = 1.5
    # 1 * 2.5 / (1 + 1.5) = 2.5 / 2.5 = 1.0
    assert term_score(1, 6, 6.0, 1.0, K1, B) == pytest.approx(1.0)


def test_average_length_doc_tf_2():
    # k1 * (...) = 1.5 (same as above)
    # 2 * 2.5 / (2 + 1.5) = 5 / 3.5 = 1.428571
    assert term_score(2, 6, 6.0, 1.0, K1, B) == pytest.approx(1.428571, abs=1e-6)


def test_short_doc_tf_1():
    # doc_len / avg = 4 / 6 = 0.666667
    # k1 * (1 - 0.75 + 0.75 * 0.666667) = 1.5 * (0.25 + 0.5) = 1.5 * 0.75 = 1.125
    # 1 * 2.5 / (1 + 1.125) = 2.5 / 2.125 = 1.176471
    assert term_score(1, 4, 6.0, 1.0, K1, B) == pytest.approx(1.176471, abs=1e-6)


def test_long_doc_tf_2():
    # doc_len / avg = 8 / 6 = 1.333333
    # k1 * (1 - 0.75 + 0.75 * 1.333333) = 1.5 * (0.25 + 1.0) = 1.5 * 1.25 = 1.875
    # 2 * 2.5 / (2 + 1.875) = 5 / 3.875 = 1.290323
    assert term_score(2, 8, 6.0, 1.0, K1, B) == pytest.approx(1.290323, abs=1e-6)


def test_long_doc_tf_3():
    # k1 * (...) = 1.875 (same doc length as above)
    # 3 * 2.5 / (3 + 1.875) = 7.5 / 4.875 = 1.538462
    assert term_score(3, 8, 6.0, 1.0, K1, B) == pytest.approx(1.538462, abs=1e-6)


def test_idf_value_is_a_plain_multiplier():
    # Same as test_long_doc_tf_2 but with idf = 0.470004 (a term in 2 of 3 docs)
    # 0.470004 * 1.290323 = 0.606456
    assert term_score(2, 8, 6.0, 0.470004, K1, B) == pytest.approx(0.606456, abs=1e-6)


def test_b_zero_golden_value():
    # b = 0 removes the length part: k1 * (1 - 0 + 0) = 1.5
    # 2 * 2.5 / (2 + 1.5) = 1.428571, whatever doc_len is
    assert term_score(2, 4, 6.0, 1.0, K1, 0.0) == pytest.approx(1.428571, abs=1e-6)


# ------------------------------------------------------------------- properties


def test_idf_is_never_negative():
    for n_docs in range(1, 30):
        for doc_freq in range(1, n_docs + 1):
            assert idf(n_docs, doc_freq) >= 0


def test_rarer_term_has_higher_idf():
    assert idf(100, 1) > idf(100, 10) > idf(100, 50) > idf(100, 100)


def test_score_rises_with_tf_but_saturates():
    scores = [term_score(tf, 6, 6.0, 1.0, K1, B) for tf in range(1, 100)]
    # it always goes up ...
    assert all(later > earlier for earlier, later in zip(scores, scores[1:]))
    # ... but each extra copy adds less than the one before ...
    gains = [later - earlier for earlier, later in zip(scores, scores[1:])]
    assert all(later < earlier for earlier, later in zip(gains, gains[1:]))
    # ... and it never passes the ceiling idf * (k1 + 1) = 2.5
    assert scores[-1] < 2.5


def test_longer_doc_scores_lower_for_same_tf_when_b_is_positive():
    short = term_score(2, 4, 6.0, 1.0, K1, B)
    long = term_score(2, 12, 6.0, 1.0, K1, B)
    assert short > long


def test_b_zero_ignores_length():
    short = term_score(2, 4, 6.0, 1.0, K1, 0.0)
    long = term_score(2, 4000, 6.0, 1.0, K1, 0.0)
    assert short == pytest.approx(long)
