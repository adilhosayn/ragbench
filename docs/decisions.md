# Decisions

Short notes on why things are the way they are.

## No dependencies

BM25, TF IDF and the reports are written with the standard library. rank-bm25 and scikit-learn would be shorter, but then the demo needs an install step and I couldn't explain the scoring line by line. The cost is speed. At 40 articles that doesn't matter. At 40,000 it would.

## A fictional corpus

I didn't want to scrape a real company's help pages and then publish them in a repo. A made up courier means I own the text and can plant near duplicates on purpose. The downside is that I wrote both the articles and the questions, so the wording lines up more than real user questions would.

## Article level recall, not chunk level

Labelling which chunk holds an answer breaks every time the chunker changes. Labelling the article doesn't. So recall@5 counts unique articles in the top results. It overstates quality a little when the right article comes back with the wrong chunk, and the weak_answer tag is there partly to catch that.

## Rank fusion for the hybrid

BM25 and cosine scores are on different scales, and mixing them with a weight means picking a weight. Reciprocal rank fusion with k = 60 has nothing to tune. On this data the hybrid isn't better than BM25 alone, and I've left it in to show that.

## An extractive answerer instead of an LLM

It can only return a sentence that exists in a retrieved chunk, so it can't invent a fact and it needs no key. It's also not very good, which is useful: it shows clearly where the answer step fails. Swapping in a model call later only means replacing `answer()`.

## What the check gates on

Only recall@5 and refusal accuracy, with a 2 point allowance. Answer F1 swings too much with the extractive answerer to be a fair gate. The check also refuses to compare runs over different corpus or question hashes, because a jump that comes from editing the questions isn't an improvement.

## Things I haven't decided

- Whether 0.5 coverage is the right refusal threshold. Raising it would fix some wrong answers and add more false refusals. I haven't swept it yet.
- Whether multi doc questions should count as answered when one of two articles comes back. Right now that's 0.5 recall for the question.
