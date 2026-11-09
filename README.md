# tinyrank

A small Python library for keyword search. It has BM25 (Okapi) ranking and a Reciprocal Rank Fusion helper. It is written from scratch and has no runtime dependencies.

## Why this exists

I built a hybrid search system (vector search plus BM25 plus RRF) and used the `rank_bm25` package for the BM25 part. I could use it, but I could not explain how it worked. So I wrote BM25 myself to learn it.

That makes this a learning project first. The code is short and has comments, so you can read all of it in one sitting. It also works, and you can use it. The tests check it against hand-computed numbers and against `rank_bm25`.

If you want to learn BM25 too, start with [How BM25 works](https://github.com/Yosef-dev116/tinyrank/blob/main/docs/HOW_BM25_WORKS.md). The `exercises/` folder in the repository has the two scoring functions as empty stubs with tests, so you can write them yourself.

## Install

```
pip install tinyrank
```

It needs Python 3.9 or newer.

## Usage

```python
from tinyrank import BM25Index, reciprocal_rank_fusion, tokenize

docs = [
    "FastAPI is a web framework for building APIs",
    "Background tasks run after the response is sent",
    "Use a virtual environment to keep packages separate",
    "The python is a large snake",
]
index = BM25Index(k1=1.5, b=0.75)
ids = index.add_documents(docs)                  # [0, 1, 2, 3]
print(index.search("background tasks", k=2))     # [(1, 2.337811270535798)]
print(tokenize("Hello, World!"))                 # ['hello', 'world']

# Merge two ranked lists of ids, for example BM25 results and vector-search results.
print(reciprocal_rank_fusion([[3, 1, 2], [1, 3, 0]], k=60))
# [(3, 0.0325...), (1, 0.0325...), (2, 0.01587...), (0, 0.01587...)]
```

Only one document contains "background" or "tasks", so `search` returns one result even though `k=2`. `search` never returns documents with a score of zero.

## API

- `BM25Index(k1=1.5, b=0.75)` creates an empty in-memory index.
  - `add_documents(docs) -> list[int]` adds a list of strings and returns their ids. Ids count up from 0. You can add more documents after you search.
  - `search(query, k=10) -> list[tuple[int, float]]` returns up to `k` `(doc_id, score)` pairs, best first. An empty query gives `[]`. `k <= 0` raises `ValueError`. A non-string query raises `TypeError`.
  - `len(index)` is the number of documents. `index.avg_doc_length` is the mean token count.
- `reciprocal_rank_fusion(rankings, k=60) -> list[tuple[id, float]]` merges ranked lists of ids, best first.
- `tokenize(text) -> list[str]` lowercases the text and returns every `\w+` match.

Ties in `search` are broken by lower doc id. Ties in `reciprocal_rank_fusion` keep the order in which ids were first seen. A word repeated in a query counts once.

## Limitations

- No stemming. `run` and `running` are different words.
- No stopword list. Common words are not removed. BM25's idf already gives them a low weight.
- The tokenizer is one regex. It does not handle languages that do not put spaces between words, such as Chinese or Japanese.
- Everything is in memory. There is no saving to disk and no removing or updating documents.
- It is pure Python and not made for huge corpora. It is fine for thousands of documents. I have not tested it on millions.

## Benchmark

Run on 2026-11-08, on a MacBook with an Apple M2 chip and 16 GB of memory. Python 3.9.6, numpy 2.0.2, `rank_bm25` 0.2.2.

Data: the 408 chunks in `data/chunks.json` and the 18 questions in `eval/questions.json` from [fastapi-docs-rag](https://github.com/Yosef-dev116/fastapi-docs-rag). Both libraries used `tinyrank.tokenize` and `k1=1.5, b=0.75`. Timings include tokenizing. The script is `benchmarks/compare_rank_bm25.py`.

Agreement between the two libraries:

- Mean top-5 overlap: 0.822. For each question I counted the chunk ids that both libraries returned in their top 5, divided by the larger result count, then averaged over the 18 questions.
- Top-1 result identical: 16 of 18 questions.
- Expected source file in the top 5, on the 15 answerable questions: 13 of 15 for both libraries.

Speed:

| Measure | tinyrank | rank_bm25 |
|---|---|---|
| Index build time, 408 chunks (best of 10 runs) | 22.2 ms | 22.0 ms |
| Index build time (mean of 10 runs) | 24.9 ms | 23.0 ms |
| Mean time per query (top 5) | 0.611 ms | 0.598 ms |

What this shows: on this corpus, the two libraries return mostly the same results, and they find the expected source file equally often. The overlap is not 1.0 because `rank_bm25` and `tinyrank` use different idf formulas. Also, some chunks have almost equal scores, so small differences change the order.

What it does not show: that either library is faster or better. I ran the benchmark three times. The numbers moved by tens of percent between runs, and neither library was always ahead. Treat the speed as equal. The corpus is small, so this says nothing about large corpora, where `rank_bm25` and numpy may behave differently. Eighteen questions is also too few to rank retrieval quality.

To reproduce, clone fastapi-docs-rag, then run `python benchmarks/compare_rank_bm25.py /path/to/fastapi-docs-rag` in a venv with `pip install -e ".[dev]"`.

## Development

```
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

The exercise tests in `exercises/` fail on purpose until you fill in the stubs. Run them with `.venv/bin/pytest exercises/`.

To publish a release, see [RELEASING.md](RELEASING.md).

## License

MIT. Copyright 2026 Yosef Mekonnen.
