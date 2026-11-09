# How BM25 works

BM25 is a way to answer one question: given a search query, which documents match it best?

It does not understand meaning. It counts words. But it counts them in a smart way, and that is why search engines still use it.

This page explains the idea in plain words. Then it works through one full example by hand. The numbers in the example are the same numbers used in `tests/test_scoring.py` and `exercises/test_scoring_exercise.py`.

The code for the math is in `src/tinyrank/scoring.py`. It is about 20 lines.

## Step 0: tokens

First, the text is cut into words. These words are called tokens. `tinyrank` lowercases the text and keeps every run of letters and digits. So `"The Cat sat."` becomes `["the", "cat", "sat"]`.

## The three ideas

BM25 gives each document a score for each query word. Then it adds the scores up. Three ideas decide each score.

### 1. Term frequency (tf)

A document that uses a word more often is probably more about that word.

`tf` is the number of times the word appears in the document. If "cat" appears 3 times, `tf = 3`.

But there is a limit. A document with "cat" 3 times is more about cats than a document with it once. A document with "cat" 30 times is not 10 times better. So BM25 lets the score rise fast at first, then flatten out. This is called saturation.

### 2. Inverse document frequency (idf)

Some words tell you a lot. Some words tell you almost nothing.

The word "the" is in almost every document. If a document contains "the", you learn nothing. The word "mat" is in very few documents. If a document contains "mat", that is a real clue.

`idf` measures this. Let N be the number of documents. Let n be the number of documents that contain the word.

```
idf = ln(1 + (N - n + 0.5) / (n + 0.5))
```

`ln` is the natural logarithm. A rare word (small n) gives a big idf. A common word (big n) gives a small idf. The result is never negative.

### 3. Length normalization

A long document has more chances to contain your word by luck. A short document that contains the word is a stronger match.

So BM25 compares each document's length to the average length. Longer than average? The score goes down a little. Shorter than average? It goes up a little.

## The two knobs: k1 and b

Two numbers let you tune the behavior.

**k1** controls saturation. It decides how fast repeated words stop helping.
- `k1 = 0`: only presence counts. Once or ten times, the same.
- A large k1: every repeat keeps helping for longer.
- Common choices are between 1.2 and 2. `tinyrank` uses 1.5.

**b** controls length normalization. It decides how much long documents are punished.
- `b = 0`: length is ignored.
- `b = 1`: full length normalization.
- The common choice is 0.75.

## The formula

For one query word in one document:

```
score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
```

For a query with several words, add up the scores of the words. A document that does not contain a word gets 0 for that word.

## A full example

There are three documents.

| id | text                              | tokens |
|----|-----------------------------------|--------|
| 0  | the cat sat down                  | 4      |
| 1  | the dog sat on the mat            | 6      |
| 2  | the cat and the cat and the dog   | 8      |

The average length is (4 + 6 + 8) / 3 = 6. We use `k1 = 1.5` and `b = 0.75`. The query is `cat`.

### Step 1: find idf

N = 3. The word "cat" is in documents 0 and 2, so n = 2.

```
idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5))
    = ln(1 + 1.5 / 2.5)
    = ln(1.6)
    = 0.470004
```

For comparison, here are three other words in the same corpus:

| word | n | idf      | meaning                              |
|------|---|----------|--------------------------------------|
| mat  | 1 | 0.980829 | only one document has it: a strong clue |
| cat  | 2 | 0.470004 | two of three documents                |
| the  | 3 | 0.133531 | every document has it: almost no clue |

### Step 2: score document 0

"cat" appears once. So `tf = 1`. The document has 4 tokens. So `doc_len = 4`.

```
length part = 1 - 0.75 + 0.75 * 4/6
            = 0.25 + 0.5
            = 0.75

denominator = tf + k1 * length part
            = 1 + 1.5 * 0.75
            = 2.125

fraction    = tf * (k1 + 1) / denominator
            = 1 * 2.5 / 2.125
            = 1.176471

score       = idf * fraction
            = 0.470004 * 1.176471
            = 0.552946
```

### Step 3: score document 2

"cat" appears twice. So `tf = 2`. The document has 8 tokens. So `doc_len = 8`.

```
length part = 1 - 0.75 + 0.75 * 8/6
            = 0.25 + 1.0
            = 1.25

denominator = 2 + 1.5 * 1.25
            = 3.875

fraction    = 2 * 2.5 / 3.875
            = 1.290323

score       = 0.470004 * 1.290323
            = 0.606456
```

### Step 4: score document 1

Document 1 does not contain "cat". Its score is 0. `tinyrank` leaves it out of the results.

### Result

| rank | document | score    |
|------|----------|----------|
| 1    | 2        | 0.606456 |
| 2    | 0        | 0.552946 |

Document 2 wins. It is longer, so it is punished a little. But it says "cat" twice, and that more than makes up for it.

You can check this with the library:

```python
from tinyrank import BM25Index

index = BM25Index(k1=1.5, b=0.75)
index.add_documents([
    "the cat sat down",
    "the dog sat on the mat",
    "the cat and the cat and the dog",
])
print(index.search("cat"))
# [(2, 0.6064562958009492), (0, 0.5529454461714537)]
```

### See saturation happen

Look at the word "the". Its idf is the same for all three documents: 0.133531. The only things that change are tf and length.

| document | tf | doc_len | fraction | score    |
|----------|----|---------|----------|----------|
| 0        | 1  | 4       | 1.176471 | 0.157096 |
| 1        | 2  | 6       | 1.428571 | 0.190759 |
| 2        | 3  | 8       | 1.538462 | 0.205433 |

The tf went from 1 to 3. That is three times more. But the fraction only went from 1.18 to 1.54. Repeats help less and less. The fraction can never pass `k1 + 1 = 2.5`, no matter how large tf gets.

## Reciprocal Rank Fusion (RRF)

Sometimes you have two or more ranked lists for the same query. For example, one from BM25 and one from a vector search. Their scores are on different scales, so you cannot just add them. RRF ignores the scores and uses only the positions. For each list, an item at position `rank` (starting at 1) earns `1 / (k + rank)` points, and `k` is usually 60. The item's final score is the sum of its points from all lists. An item that is near the top of several lists wins. An item that is at the top of only one list can still do well. Because it only uses positions, it needs no tuning of weights and works with any kind of ranker.

## What to read next

1. `src/tinyrank/scoring.py` for the two formulas in code.
2. `src/tinyrank/index.py` for how the inverted index finds documents and calls those formulas.
3. `exercises/` to write the two formulas yourself.
