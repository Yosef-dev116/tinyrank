"""The BM25 math, and nothing else.

This file is the heart of the library. It holds two small pure functions.
"Pure" means the output depends only on the inputs. There is no state here.
The index in ``index.py`` calls these two functions and does the bookkeeping.

If you want to learn BM25, read this file first. Then read docs/HOW_BM25_WORKS.md.
"""

from __future__ import annotations

import math


def idf(n_docs: int, doc_freq: int) -> float:
    """How rare a term is. Rare terms get a big number. Common terms get a small one.

    Formula (the Lucene / Robertson form)::

        idf = ln(1 + (N - n + 0.5) / (n + 0.5))

    Symbols:
        N (``n_docs``)    How many documents are in the corpus.
        n (``doc_freq``)  How many of those documents contain the term at least once.
        ln                The natural logarithm (``math.log``).

    The ``0.5`` values keep the fraction safe. Without them, a term that is in
    every document would give ``0`` on top, and a term in no document would
    divide by zero.

    The ``1 +`` inside the log is the reason the result is never negative.
    The fraction is never below zero, so the log is never below ``ln(1) = 0``.
    Some other BM25 versions leave out the ``1 +``. Those versions go negative
    for terms that appear in more than half of the documents.

    Example: with 3 documents and a term in 1 of them, the result is
    ``ln(1 + 2.5 / 1.5) = ln(8/3) = 0.98083``.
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

    Symbols:
        tf (``tf``)                  Term frequency. How many times the term
                                     appears in this document.
        doc_len (``doc_len``)        How many tokens are in this document.
        avg_doc_len (``avg_doc_len``) The mean number of tokens per document
                                     across the whole corpus.
        idf (``idf_value``)          The rarity number from ``idf()``.
        k1 (``k1``)                  Controls how fast repeated words stop
                                     helping. ``k1 = 0`` means "only whether the
                                     word is present counts". A big ``k1`` means
                                     every repeat keeps helping. Typical: 1.2 to 2.
        b (``b``)                    Controls how much document length is
                                     punished. ``b = 0`` ignores length. ``b = 1``
                                     is full length normalization. Typical: 0.75.

    Two ideas are packed into the fraction:

    * Saturation. The ``tf / (tf + something)`` shape rises fast, then flattens.
      The tenth copy of a word helps far less than the second.
    * Length normalization. The ``doc_len / avg_doc_len`` ratio makes the
      denominator bigger for long documents. A bigger denominator means a lower
      score. A long document has more chances to contain a word by luck.

    Example: with ``idf_value = 1``, ``tf = 2``, ``doc_len = avg_doc_len``,
    ``k1 = 1.5`` and ``b = 0.75``, the result is ``2 * 2.5 / (2 + 1.5) = 1.42857``.
    """
    length_ratio = doc_len / avg_doc_len
    norm = k1 * (1.0 - b + b * length_ratio)
    return idf_value * tf * (k1 + 1.0) / (tf + norm)
