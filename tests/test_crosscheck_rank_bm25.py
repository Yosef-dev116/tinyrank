"""Compare tinyrank with the rank_bm25 package on a small corpus.

The two libraries use the same score formula for one term in one document.
They differ in the idf part:

* tinyrank:   ln(1 + (N - n + 0.5) / (n + 0.5))   never negative
* rank_bm25:  ln(N - n + 0.5) - ln(n + 0.5)       negative when n > N / 2, and
              rank_bm25 then swaps in a small positive value (0.25 * average idf)

So the raw scores are not equal. We compare the rank order of the best results
instead. The corpus and queries below are chosen so the best document is clear
and not a tie. rank_bm25 is a dev dependency only.
"""

import pytest

rank_bm25 = pytest.importorskip("rank_bm25")

from tinyrank import BM25Index, tokenize  # noqa: E402

CORPUS = [
    "Python is a programming language that lets you work quickly",
    "The python is a large snake found in Africa and Asia",
    "FastAPI is a modern web framework for building APIs with Python",
    "Snakes shed their skin as they grow, and a python can grow very long",
    "Dependency injection in FastAPI lets you share logic between path operations",
    "Background tasks run after the response is returned to the client",
    "Use a virtual environment to keep Python packages separate for each project",
    "Cats are small carnivorous mammals that are often kept as pets",
    "The dog is a loyal pet and a close friend of people",
    "Path parameters are declared in the route using curly braces",
    "Query parameters are the key value pairs after the question mark in a URL",
    "Pydantic models validate request bodies and give clear error messages",
]

QUERIES = [
    "snake skin",
    "virtual environment packages",
    "background tasks response",
    "pydantic validate request body",
    "dependency injection",
    "pet cat",
    "query parameters url",
]


@pytest.fixture(scope="module")
def both():
    ours = BM25Index(k1=1.5, b=0.75)
    ours.add_documents(CORPUS)
    theirs = rank_bm25.BM25Okapi([tokenize(doc) for doc in CORPUS], k1=1.5, b=0.75)
    return ours, theirs


def theirs_ranking(theirs, query):
    scores = theirs.get_scores(tokenize(query))
    # rank_bm25 returns a score for every document. Drop the zeros, as tinyrank does.
    matches = [i for i in range(len(scores)) if scores[i] > 0]
    return sorted(matches, key=lambda i: (-scores[i], i))


@pytest.mark.parametrize("query", QUERIES)
def test_top_1_matches_rank_bm25(both, query):
    ours, theirs = both
    our_top = ours.search(query, k=1)[0][0]
    their_top = theirs_ranking(theirs, query)[0]
    assert our_top == their_top


@pytest.mark.parametrize("query", QUERIES)
def test_top_3_sets_match_rank_bm25(both, query):
    ours, theirs = both
    our_top3 = {doc_id for doc_id, _ in ours.search(query, k=3)}
    their_top3 = set(theirs_ranking(theirs, query)[:3])
    assert our_top3 == their_top3
