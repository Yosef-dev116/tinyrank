import pytest

from tinyrank import BM25Index, reciprocal_rank_fusion


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add_documents(["hello world"])
    return idx


@pytest.mark.parametrize("k", [0, -1, -100])
def test_search_rejects_non_positive_k(index, k):
    with pytest.raises(ValueError):
        index.search("hello", k=k)


@pytest.mark.parametrize("k", [2.5, "3", None, True])
def test_search_rejects_non_int_k(index, k):
    with pytest.raises(TypeError):
        index.search("hello", k=k)


@pytest.mark.parametrize("query", [None, 5, ["hello"], b"hello"])
def test_search_rejects_non_str_query(index, query):
    with pytest.raises(TypeError):
        index.search(query)


@pytest.mark.parametrize("bad", [None, 5, b"bytes", ["nested"]])
def test_add_documents_rejects_non_str_document(bad):
    idx = BM25Index()
    with pytest.raises(TypeError):
        idx.add_documents(["fine", bad])


def test_failed_add_documents_adds_nothing():
    idx = BM25Index()
    with pytest.raises(TypeError):
        idx.add_documents(["fine", 123])
    assert len(idx) == 0
    assert idx.search("fine") == []
    assert idx.add_documents(["ok"]) == [0]


def test_add_documents_rejects_a_bare_string():
    with pytest.raises(TypeError):
        BM25Index().add_documents("one string, not a list")


def test_add_documents_accepts_any_iterable_of_str():
    idx = BM25Index()
    assert idx.add_documents(d for d in ["a", "b"]) == [0, 1]
    assert idx.add_documents(("c",)) == [2]


@pytest.mark.parametrize("kwargs", [{"k1": -0.1}, {"b": -0.1}, {"b": 1.1}])
def test_constructor_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        BM25Index(**kwargs)


@pytest.mark.parametrize("k", [0, -5])
def test_rrf_rejects_non_positive_k(k):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1, 2]], k=k)
