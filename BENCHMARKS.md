# What the retrieval experiment showed

**BM25 was the strongest individual method on this collection.** It returned at least one labelled passage in the first five results for 925 of 1,092 questions. It missed 167. I would start with BM25 for this corpus and investigate which questions justify the cost of another retrieval step.

[Study design](RESEARCH_PROTOCOL.md) · [Summary CSV](research/colab-v1/summary.csv) · [Scored rows](research/colab-v1/scores.csv.gz) · [Verification script](research/colab-v1/verify.py)

## One corpus, five rankings

The Google Colab T4 run covered 1,092 queries from 112 families. Each method ran once per query, giving 5,460 score rows. The remaining records in the 2,000-question collection belong to development, validation or other tasks such as clarification.

| Method | Top-five hits | Hit@5 | Query MRR@5 | Family MRR@5 | Family nDCG@5 | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Dense | 356 | 32.60% | 0.2293 | 0.2312 | 0.1924 | 7.305 |
| B · BM25 | 925 | 84.71% | 0.7063 | 0.6966 | 0.6237 | 5.455 |
| C · Fusion | 711 | 65.11% | 0.4955 | 0.4878 | 0.4151 | 13.951 |
| D · Full reranking | 757 | 69.32% | 0.6107 | 0.6014 | 0.5379 | 45.713 |
| E · Selective reranking | 763 | 69.87% | 0.6140 | 0.6052 | 0.5391 | 44.597 |

A query average counts every wording equally. A family average gives a topic with three wordings as much weight as one with twenty. BM25 leads under both approaches. The timings cover retrieval only. They do not measure laptop performance or the time a student waits for a generated answer.

## Where the methods differed

- **Names.** Entity lookups account for 574 questions. BM25 found a passage for 547 of them. That mix favours a close look at exact terms. Even outside the entity category BM25 led on Hit@5, with 378 hits in 518 queries.
- **Academic questions.** Fusion found a passage for 51 of 56 questions, compared with 39 for BM25. There were only five families in this category.
- **Lists.** Selective reranking found a passage for 20 of 38 queries, compared with 16 for full reranking. Mean time fell from 40.36 to 14.05 ms in this group. Fusion alone also found 20 and averaged 11.37 ms. These 38 questions came from five families.
- **Hindi.** On the 125 queries tagged with the Hindi language code, BM25 found 84 hits, fusion 71, full reranking 25 and selective reranking 29. A useful follow-up would compare the same intent across languages.

## How much changed across families?

These are differences in family means. Positive values favour the first method in each pair. Intervals are paired 95% bootstrap intervals. The p-values use Holm adjustment within each metric.

| Comparison | MRR@5 change [interval] | Adjusted p | nDCG@5 change [interval] | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| B − A | +0.4654 [0.3923, 0.5361] | < 0.001 | +0.4313 [0.3642, 0.4953] | < 0.001 |
| C − A | +0.2566 [0.2176, 0.2987] | < 0.001 | +0.2227 [0.1922, 0.2540] | < 0.001 |
| D − A | +0.3703 [0.3141, 0.4246] | < 0.001 | +0.3455 [0.2932, 0.3943] | < 0.001 |
| E − A | +0.3740 [0.3174, 0.4279] | < 0.001 | +0.3467 [0.2947, 0.3953] | < 0.001 |
| E − D | +0.0037 [−0.0012, 0.0107] | 0.4375 | +0.0011 [−0.0011, 0.0040] | 0.3125 |

Fusion improved on dense retrieval in this experiment. Adding terms to a dense search helped, but BM25 alone still led the table. The paired comparisons above use dense retrieval as the main baseline. They do not test BM25 directly against each alternative.

Switching from full to selective reranking gained nine top-five hits and lost three. Family MRR changed in only six families. The interval includes zero, so the evidence for an overall improvement is inconclusive. The 65% reduction in mean time on list questions shrinks to 2.4% across all queries.

## What needs another look

1. All scored questions came from corpus templates or paraphrases. The 112 families share 84 distinct reference answer strings. Some families use the same answer, so the number of families alone does not guarantee independent information needs.
2. No family ID crosses a split. Two pairs of questions match across validation and test after removing punctuation and whitespace and ignoring case. The corpus is shared by design. Nine test questions have exactly the same set of relevant passage IDs as a development or validation question.
3. In 21 of 37 numerical questions the prompt gives the reference amount. Another prompt gives a different amount. These cases may reward term matching. Keep the original scores intact and write fresh, independently reviewed questions for a new test.
4. The earlier local work recorded 1,470 vectors for 1,728 passages. Check the index, passage IDs and corpus hashes together before another run. These score files cannot confirm index alignment or independent human judgements.

The earlier 100-question evaluation used a different task and scoring method. I have retired the previous headline percentages because the available files do not substantiate them as comparable rank-based results. A retrieval hit does not establish that the final answer was correct.

## Check the results locally

From the repository root, run the following in a separate Python environment with NumPy, pandas and SciPy. The check was tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0.

```sh
python research/colab-v1/verify.py
```

The script checks that every query has one row per method and that the exported scores are consistent with a possible binary relevance pattern in the first ten ranks. It recomputes all 40 summary cells, family means, paired tests, subgroup counts and latency percentiles. Very small p-values are printed in scientific notation. The original export rounded some to zero.

The compressed CSV uses numerical identifiers in place of query and family names. It retains the scores, language, category and count of relevant passages. The original records contain contact details, so I have omitted the text and evidence excerpts. Recreating the rankings would also require the exact corpus, model versions, runner and ranked passage IDs. This release lets readers check the arithmetic from the exported scores.
