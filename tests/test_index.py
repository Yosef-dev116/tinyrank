import pytest

from tinyrank import BM25Index

# The corpus from docs/HOW_BM25_WORKS.md. Lengths are 4, 6 and 8.
DOCS = [
    "the cat sat down",
    "the dog sat on the mat",
    "the cat and the cat and the dog",
]


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add_documents(DOCS)
    return idx


def test_add_documents_returns_sequential_ids():
    idx = BM25Index()
    assert idx.add_documents(["a", "b"]) == [0, 1]
    assert idx.add_documents(["c"]) == [2]
    assert len(idx) == 3


def test_average_doc_length(index):
    assert index.avg_doc_length == pytest.approx(6.0)
    assert BM25Index().avg_doc_length == 0.0


def test_search_matches_hand_computed_scores(index):
    # idf("cat") = ln(1.6) = 0.470004 (cat is in 2 of 3 docs)
    # doc 2: tf 2, len 8 -> 0.470004 * 1.290323 = 0.606456
    # doc 0: tf 1, len 4 -> 0.470004 * 1.176471 = 0.552946
    # doc 1 has no "cat", so it is not returned.
    results = index.search("cat")
    assert [doc_id for doc_id, _ in results] == [2, 0]
    assert results[0][1] == pytest.approx(0.606456, abs=1e-6)
    assert results[1][1] == pytest.approx(0.552946, abs=1e-6)


def test_multi_term_query_adds_the_term_scores(index):
    # "dog": doc 1 (tf 1, len 6) = 0.470004 * 1.0 = 0.470004
    #        doc 2 (tf 1, len 8) = 0.470004 * 0.869565 = 0.408699
    # doc 2 total for "cat dog" = 0.606456 + 0.408699 = 1.015155
    results = dict(index.search("cat dog"))
    assert results[2] == pytest.approx(1.015155, abs=1e-6)
    assert results[0] == pytest.approx(0.552946, abs=1e-6)
    assert results[1] == pytest.approx(0.470004, abs=1e-6)
    assert [doc_id for doc_id, _ in index.search("cat dog")] == [2, 0, 1]


def test_rare_word_beats_common_word(index):
    # "mat" is only in doc 1. "the" is in every doc.
    assert index.search("the mat")[0][0] == 1


def test_results_are_sorted_best_first(index):
    scores = [score for _, score in index.search("the cat dog mat")]
    assert scores == sorted(scores, reverse=True)


def test_k_limits_the_number_of_results(index):
    assert len(index.search("the", k=2)) == 2
    assert len(index.search("the", k=50)) == 3


def test_documents_without_any_query_term_are_skipped(index):
    assert index.search("mat") == [(1, pytest.approx(0.980829, abs=1e-6))]
    assert index.search("zebra") == []


def test_ties_break_by_lower_doc_id():
    idx = BM25Index()
    idx.add_documents(["apple pie", "apple pie", "banana split"])
    assert [doc_id for doc_id, _ in idx.search("apple")] == [0, 1]


def test_query_is_case_and_punctuation_insensitive(index):
    assert index.search("CAT!!") == index.search("cat")


def test_repeated_query_word_does_not_change_the_score(index):
    assert index.search("cat cat cat") == index.search("cat")


def test_add_documents_after_searching(index):
    before = index.search("cat")
    new_ids = index.add_documents(["a cat video", "nothing here"])
    assert new_ids == [3, 4]
    after = index.search("cat")
    assert 3 in [doc_id for doc_id, _ in after]
    assert len(after) == len(before) + 1
    # N and the average length changed, so the old scores changed too.
    assert dict(after)[0] != dict(before)[0]


def test_incremental_index_equals_one_shot_index():
    one_shot = BM25Index()
    one_shot.add_documents(DOCS)
    step_by_step = BM25Index()
    for doc in DOCS:
        step_by_step.search("cat")  # search in between adds
        step_by_step.add_documents([doc])
    assert step_by_step.search("the cat dog") == one_shot.search("the cat dog")


def test_empty_query_and_empty_index():
    idx = BM25Index()
    assert idx.search("anything") == []
    idx.add_documents(["hello world"])
    assert idx.search("") == []
    assert idx.search("   ?!  ") == []


def test_empty_document_is_allowed():
    idx = BM25Index()
    assert idx.add_documents(["", "hello"]) == [0, 1]
    results = idx.search("hello")
    assert [doc_id for doc_id, _ in results] == [1]


def test_all_empty_documents_do_not_crash():
    idx = BM25Index()
    idx.add_documents(["", "..."])
    assert idx.search("hello") == []


def test_k1_and_b_change_the_scores():
    default = BM25Index()
    no_length = BM25Index(b=0.0)
    for idx in (default, no_length):
        idx.add_documents(DOCS)
    assert default.search("cat") != no_length.search("cat")
    # With b = 0, length is ignored, so doc 2 (tf 2) beats doc 0 (tf 1) by tf alone.
    assert [i for i, _ in no_length.search("cat")] == [2, 0]
