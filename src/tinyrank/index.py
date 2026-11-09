"""An in-memory BM25 index built on an inverted index."""

from __future__ import annotations

from collections.abc import Iterable

from .scoring import idf, term_score
from .tokenizer import tokenize


class BM25Index:
    """Add documents, then search them with BM25 (Okapi) scoring.

    Document ids are integers. The first document you add gets id 0,
    the next gets id 1, and so on. They never change.

    Internals (all plain Python):

    * ``_postings``: ``term -> {doc_id: term_freq}``. This is the inverted index.
      To score a query we only look at the documents listed under its terms.
      The number of documents that contain a term is the length of its posting dict.
    * ``_doc_lengths``: ``doc_lengths[doc_id]`` is the token count of that document.
    * ``_total_length``: the sum of all lengths, kept as a running total so
      the average length is cheap to get after every ``add_documents`` call.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Create an empty index.

        Args:
            k1: How fast repeated words stop helping. Must be zero or more.
            b: How strongly long documents are punished. Must be from 0 to 1.
        """
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {b}")
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_lengths: list[int] = []
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._doc_lengths)

    @property
    def avg_doc_length(self) -> float:
        """Mean number of tokens per document. ``0.0`` for an empty index."""
        if not self._doc_lengths:
            return 0.0
        return self._total_length / len(self._doc_lengths)

    def add_documents(self, documents: Iterable[str]) -> list[int]:
        """Add documents and return their new ids, in the same order.

        You can call this again after searching. Later searches see the new
        documents, and the average length and document counts update.

        If any item is not a ``str``, nothing is added and ``TypeError`` is raised.
        """
        if isinstance(documents, str):
            raise TypeError("documents must be an iterable of str, not a single str")
        docs = list(documents)
        for doc in docs:
            if not isinstance(doc, str):
                raise TypeError(f"every document must be a str, got {type(doc).__name__}")

        new_ids: list[int] = []
        for doc in docs:
            doc_id = len(self._doc_lengths)
            tokens = tokenize(doc)
            for token in tokens:
                postings = self._postings.setdefault(token, {})
                postings[doc_id] = postings.get(doc_id, 0) + 1
            self._doc_lengths.append(len(tokens))
            self._total_length += len(tokens)
            new_ids.append(doc_id)
        return new_ids

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return up to ``k`` ``(doc_id, score)`` pairs, best first.

        Only documents that contain at least one query term are returned,
        so every score is above zero. Ties are broken by lower doc id first.
        A term repeated in the query counts once.

        Raises:
            ValueError: if ``k`` is zero or negative.
            TypeError: if ``query`` is not a ``str`` or ``k`` is not an ``int``.
        """
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, got {type(k).__name__}")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")

        terms = list(dict.fromkeys(tokenize(query)))  # unique, keeps order
        if not terms or not self._doc_lengths:
            return []

        n_docs = len(self._doc_lengths)
        avg_len = self.avg_doc_length
        scores: dict[int, float] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf_value = idf(n_docs, len(postings))
            for doc_id, tf in postings.items():
                scores[doc_id] = scores.get(doc_id, 0.0) + term_score(
                    tf, self._doc_lengths[doc_id], avg_len, idf_value, self.k1, self.b
                )

        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return ranked[:k]
