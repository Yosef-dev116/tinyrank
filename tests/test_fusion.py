import pytest

from tinyrank import reciprocal_rank_fusion


def test_hand_computed_example():
    # Lists: A = [1, 2, 3], B = [3, 1, 4], k = 60.
    # Item 1: rank 1 in A, rank 2 in B -> 1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
    # Item 3: rank 3 in A, rank 1 in B -> 1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266
    # Item 2: rank 2 in A only         -> 1/62                              = 0.016129
    # Item 4: rank 3 in B only         -> 1/63                              = 0.015873
    result = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [item for item, _ in result] == [1, 3, 2, 4]
    scores = dict(result)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[2] == pytest.approx(1 / 62)
    assert scores[4] == pytest.approx(1 / 63)


def test_spec_example_has_a_tie_that_keeps_first_seen_order():
    # [3,1,2] and [1,3,4]: items 3 and 1 both score 1/61 + 1/62, so they tie.
    # Items 2 and 4 both score 1/63 and tie. First seen wins: 3, 1, 2, 4.
    result = reciprocal_rank_fusion([[3, 1, 2], [1, 3, 4]], k=60)
    assert [item for item, _ in result] == [3, 1, 2, 4]
    assert result[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert result[0][1] == result[1][1]


def test_item_in_both_lists_beats_items_in_one_list():
    result = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
    assert result[0][0] == "b"


def test_k_changes_the_scores():
    # With k = 1: item x at rank 1 scores 1/2. With k = 60 it scores 1/61.
    assert reciprocal_rank_fusion([["x"]], k=1)[0][1] == pytest.approx(0.5)
    assert reciprocal_rank_fusion([["x"]], k=60)[0][1] == pytest.approx(1 / 61)


def test_duplicate_in_one_list_counts_once():
    # "a" is at rank 1 and rank 2, but only rank 1 counts. "b" is at rank 3.
    result = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert result["a"] == pytest.approx(1 / 61)
    assert result["b"] == pytest.approx(1 / 63)


def test_works_with_string_ids():
    result = reciprocal_rank_fusion([["doc-a", "doc-b"], ["doc-b"]])
    assert result[0][0] == "doc-b"


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_single_list_keeps_its_order():
    assert [i for i, _ in reciprocal_rank_fusion([[5, 4, 9]])] == [5, 4, 9]
