# ragbench

A small offline lab for testing RAG retrieval setups against a fixed set of labelled questions. It runs on a laptop with plain Python, no API keys, no model downloads and no network.

Open index.html in a browser for a plain visual summary of what ragbench measures, the last run numbers, and its limits.

## Why I made it

Most RAG demos I see show one nice answer and stop there. I wanted something that tells me, for a whole question set, where retrieval misses, where the answer step goes wrong and whether a change made things worse. I also wanted a check that can fail a build, the same way a unit test does.

The corpus is a made up help centre for a courier called Mehran Parcel Co. (40 articles). I picked a courier because I know the kind of questions people ask one: COD charges, branch hours, lost parcels.

## How to run it

Python 3.10 or newer. No dependencies apart from pytest for the tests.

```
git clone <this repo>
cd ragbench
pip install -e ".[test]"
```

Then run the demo, the HTML report and the tests:

```
python -m ragbench.demo
python -m ragbench run --html
python -m pytest -q
```

The report is written in the `reports` folder. `--html` takes no filename. With the default setup the file is `reports/paragraph-hybrid.html`. Open it in a browser to see every question and its failure tags. On Windows:

```powershell
start reports\paragraph-hybrid.html
```

The demo answers five sample questions, runs all nine chunker and retriever combinations and writes its own report to `reports/demo.html`.

Other commands:

```
ragbench sweep
ragbench check runs/paragraph-hybrid.json
ragbench compare runs/fixed-bm25.json runs/paragraph-hybrid.json
```

`ragbench check` exits with 1 if recall@5 or refusal accuracy drops more than 2 points below `baseline.json`. CI runs it after the tests.

## What's in it

- `corpus/`: 40 articles. Four pairs are near duplicates that differ in one fact (a03/a04, a10/a11, a20/a21, a30/a31).
- `data/questions.jsonl`: 60 questions. 35 factual, 10 that need two articles, 8 the help centre can't answer, 7 traps aimed at one side of a near duplicate pair.
- Chunkers: fixed 400 characters with 80 overlap, fixed 200 with 40, and one chunk per paragraph. The article title goes in front of every chunk.
- Retrievers: BM25 and TF IDF written by hand, plus a hybrid that fuses their ranks (reciprocal rank fusion, k = 60).
- An extractive answerer. It returns one sentence from the top three chunks, or refuses if no sentence covers at least half of the question's terms.
- Failure tags per question: retrieval_miss, ranked_low, distractor_won, split_answer, false_refusal, answered_unanswerable, wrong_citation, weak_answer.

## Results on the bundled data

These come from `baseline.json` (paragraph chunks, hybrid retrieval), run on 22 Dec 2026. There is no LLM yet, the answerer only copies sentences, and the parcel help centre is fake. They're numbers on 60 questions I wrote for a corpus I wrote, so they say how the setups compare here and nothing about real traffic.

| metric | value |
|---|---|
| recall@5 | 95.2% |
| MRR | 0.91 |
| answer token F1 | 0.33 |
| refusal accuracy | 62.5% |

All nine configs land on the same recall@5. MRR only moves a little.

## What's weak

- Retrieval is close to saturated on this corpus, so the sweep can't tell the setups apart. The corpus is too small and too clean. That's the first thing I'd fix: more articles, messier wording, questions written by someone other than me.
- The traps are too easy. None of the trap questions pulled the wrong twin to the top. The one distractor win was on a two part question.
- The answerer is the real weak point. Two part questions mostly get refused (they make up most of the false refusals) because one sentence can't cover both parts. Some questions it should refuse get answered, because common words in the question, like the company name or "tracking number", match ordinary sentences well enough to pass the threshold.
- Answer F1 is low partly by design. A full sentence is scored against a short reference, so a correct answer can still score low. I don't gate on it for that reason.
- Token F1 can't match "two" to "2". There's an xfail test that shows this.
- Article level recall only. A chunk can be from the right article and still not hold the answer.

## What broke while building it

- A dataset test that checks each reference appears in a gold article failed on q03 because of letter case ("Book before 11 AM" vs "book before 11 AM"). Fixed by comparing in lowercase.
- The weak_answer rule split text on spaces, so "days." never matched "days". It now uses the same tokens as token F1.
- `pip install -e .` failed at first because setuptools found corpus, data and tests as top level folders. pyproject now packages only `ragbench`.

## Next

More and messier data first, then a second answerer that can join two sentences, then a cross encoder reranker as an optional extra. Decision notes are in `docs/decisions.md`.
