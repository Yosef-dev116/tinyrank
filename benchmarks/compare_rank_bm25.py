"""Compare tinyrank with rank_bm25 on a real corpus. Not run in CI.

Data: data/chunks.json and eval/questions.json from
https://github.com/Yosef-dev116/fastapi-docs-rag (clone it, do not modify it).

Usage:
    .venv/bin/python benchmarks/compare_rank_bm25.py /path/to/fastapi-docs-rag

What it measures:
  (a) overlap: for each question, how many of the top-5 chunk ids are the same
      in both libraries, divided by the larger result count. Then the mean.
  (b) build time: tokenize + index all chunks. Best and mean of several runs.
  (c) query time: mean time for one query, tokenize + score + take the top 5.
  (d) hit@5: how often the chunk list contains a chunk from the question's
      expected source file. Only for the answerable questions.

Both libraries use tinyrank.tokenize, so any difference comes from the
scoring, not from tokenizing. The timing includes tokenizing for both.
"""

import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from tinyrank import BM25Index, tokenize

TOP_K = 5
BUILD_RUNS = 10
QUERY_REPEATS = 50


def load(repo: Path):
    chunks = json.loads((repo / "data" / "chunks.json").read_text())
    questions = json.loads((repo / "eval" / "questions.json").read_text())
    return chunks, questions


def build_tinyrank(texts):
    index = BM25Index(k1=1.5, b=0.75)
    index.add_documents(texts)
    return index


def build_rank_bm25(texts):
    return BM25Okapi([tokenize(t) for t in texts], k1=1.5, b=0.75)


def search_tinyrank(index, query):
    return [doc_id for doc_id, _ in index.search(query, k=TOP_K)]


def search_rank_bm25(bm25, query):
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores, kind="stable")[:TOP_K]
    return [int(i) for i in order if scores[i] > 0]


def time_builds(fn, texts):
    times = []
    for _ in range(BUILD_RUNS):
        start = time.perf_counter()
        fn(texts)
        times.append(time.perf_counter() - start)
    return times


def mean_query_time(search, engine, queries):
    start = time.perf_counter()
    for _ in range(QUERY_REPEATS):
        for q in queries:
            search(engine, q)
    return (time.perf_counter() - start) / (QUERY_REPEATS * len(queries))


def main():
    repo = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fastapi-docs-rag")
    chunks, questions = load(repo)
    texts = [c["content"] for c in chunks]
    queries = [q["question"] for q in questions]

    ours = build_tinyrank(texts)
    theirs = build_rank_bm25(texts)

    overlaps, exact_top1 = [], 0
    hits = {"tinyrank": [0, 0], "rank_bm25": [0, 0]}
    for q in questions:
        a = search_tinyrank(ours, q["question"])
        b = search_rank_bm25(theirs, q["question"])
        denominator = max(len(a), len(b), 1)
        overlaps.append(len(set(a) & set(b)) / denominator)
        exact_top1 += bool(a and b and a[0] == b[0])
        if q.get("type") == "answerable":
            for name, ids in (("tinyrank", a), ("rank_bm25", b)):
                hits[name][1] += 1
                hits[name][0] += any(chunks[i]["source"] == q["expected_source"] for i in ids)

    t_build = time_builds(build_tinyrank, texts)
    r_build = time_builds(build_rank_bm25, texts)
    t_query = mean_query_time(search_tinyrank, ours, queries)
    r_query = mean_query_time(search_rank_bm25, theirs, queries)

    print(f"corpus: {len(chunks)} chunks, {len(questions)} questions")
    print(f"python {platform.python_version()} on {platform.machine()} ({platform.platform()})")
    print(f"numpy {np.__version__}")
    print(f"mean top-{TOP_K} overlap with rank_bm25: {statistics.mean(overlaps):.3f}")
    print(f"top-1 identical: {exact_top1}/{len(questions)}")
    for name, (hit, total) in hits.items():
        print(f"hit@{TOP_K} on answerable questions, {name}: {hit}/{total}")
    print(f"build time tinyrank:  best {min(t_build)*1000:.1f} ms, mean {statistics.mean(t_build)*1000:.1f} ms ({BUILD_RUNS} runs)")
    print(f"build time rank_bm25: best {min(r_build)*1000:.1f} ms, mean {statistics.mean(r_build)*1000:.1f} ms ({BUILD_RUNS} runs)")
    print(f"mean query time tinyrank:  {t_query*1000:.3f} ms")
    print(f"mean query time rank_bm25: {r_query*1000:.3f} ms")


if __name__ == "__main__":
    main()
