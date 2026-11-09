"""EXERCISE (completed): the two BM25 functions.

How to use this file:

1. Read docs/HOW_BM25_WORKS.md first.
2. Replace each ``raise NotImplementedError`` with real code.
3. Run the checks from the project root:

       .venv/bin/pytest exercises/ -v

4. When all tests pass, you have written BM25 scoring.
   Compare your code with src/tinyrank/scoring.py.

Only ``math`` is needed. Do not import from ``tinyrank`` here.
"""

import math


def idf(n_docs: int, doc_freq: int) -> float:
    """How rare a term is. Rare terms get a big number.

    Formula::

        idf = ln(1 + (N - n + 0.5) / (n + 0.5))

    N (``n_docs``)   is the number of documents in the corpus.
    n (``doc_freq``) is the number of documents that contain the term.
    ln is the natural log, ``math.log``.

    The result is never negative.
    """
    return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def term_score(
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    idf_value: float,
    k1: float,
    b: float,
) -> float:
    """How much one query term adds to one document's score.

    Formula::

        score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))

    tf          how many times the term appears in this document
    doc_len     number of tokens in this document
    avg_doc_len mean number of tokens per document in the corpus
    idf_value   the number from ``idf()``
    k1          how fast repeated words stop helping (typical 1.5)
    b           how much long documents are punished, from 0 to 1 (typical 0.75)
    """
    length_ratio = doc_len / avg_doc_len
    norm = k1 * (1.0 - b + b * length_ratio)
    return idf_value * tf * (k1 + 1.0) / (tf + norm)
