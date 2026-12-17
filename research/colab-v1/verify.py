"""Check the exported retrieval scores. No model, network or query text needed."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
SCORES = HERE / "scores.csv.gz"
DIGEST = "3f7efbeb5c67caf187776ae9d646a7de84c53cbe568da0170e61897b1ebf174b"
PAIRS = ["BA", "CA", "DA", "EA", "ED"]


def check_scores(rows):
    """Check every row against possible binary relevance patterns at ranks 1–10."""
    ranks = np.arange(1, 11)
    mask = (np.arange(1024)[:, None] >> (ranks - 1)) & 1
    discounts = 1 / np.log2(1 + ranks)
    for count, group in rows.groupby("relevant_count"):
        candidates = mask[mask.sum(axis=1) <= count]
        metrics = {}
        for k in (1, 3, 5, 10):
            hits = candidates[:, :k]
            metrics[f"hit@{k}"] = hits.max(axis=1)
            if k >= 5:
                metrics[f"mrr@{k}"] = (hits / ranks[:k]).max(axis=1)
                metrics[f"precision@{k}"] = hits.sum(axis=1) / k
                metrics[f"recall@{k}"] = hits.sum(axis=1) / count
                ideal = discounts[:min(count, k)].sum()
                metrics[f"ndcg@{k}"] = (hits @ discounts[:k]) / ideal
        precision = candidates.cumsum(axis=1) / ranks
        metrics["map@10"] = (precision * candidates).sum(axis=1) / min(count, 10)
        possible = set(map(tuple, np.column_stack(list(metrics.values())).round(9)))
        observed = group[list(metrics)].to_numpy().round(9)
        if any(tuple(row) not in possible for row in observed):
            raise ValueError(f"Inconsistent rank metrics at relevant_count={count}")


def compare(family_scores):
    """Use paired family differences, resampling the same indices for each contrast."""
    results = []
    for left, right in PAIRS:
        diff = (family_scores[left] - family_scores[right]).to_numpy()
        rng = np.random.default_rng(42)
        samples = rng.choice(diff, size=(2000, len(diff))).mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        nonzero = diff[diff != 0]
        p = wilcoxon(nonzero, alternative="two-sided").pvalue if nonzero.size else 1.
        results.append([left + "-" + right, len(nonzero), diff.mean(), low, high,
                        diff.mean() / diff.std(ddof=1), p])
    frame = pd.DataFrame(results, columns=["pair", "changed", "delta", "lo", "hi", "dz", "p"])
    ordered = frame.p.sort_values()
    adjusted = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    frame["holm"] = adjusted
    return frame


def main():
    if sha256(SCORES.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected score archive. Check the file before comparing results.")
    rows = pd.read_csv(SCORES)
    counts = pd.crosstab(rows.query_id, rows["mode"])
    if counts.shape != (1092, 5) or not counts.eq(1).all().all():
        raise ValueError("Expected one score per query and method")
    labels = rows.groupby("query_id")[["family", "category", "language", "relevant_count"]]
    if rows.family.nunique() != 112 or labels.nunique().ne(1).any().any():
        raise ValueError("Inconsistent query metadata")
    check_scores(rows)
    expected = pd.read_csv(HERE / "summary.csv", index_col="mode")
    expected.index = expected.index.str[0]
    groups = rows.groupby("mode")
    actual = groups[list(expected)].mean().round(4)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    print("All 40 summary values agree. Hit@5 counts and query averages")
    print(actual.assign(hits=groups["hit@5"].sum()).to_string())
    family = rows.groupby(["family", "mode"])[["mrr@5", "ndcg@5"]].mean()
    print("\nFamily averages")
    print(family.groupby("mode").mean())
    for metric in family:
        print("\n", metric)
        print(compare(family[metric].unstack()).to_string(index=False))
    for key in ["category", "language"]:
        print("\nHit@5 totals by", key)
        print(rows.groupby([key, "mode"])["hit@5"].sum().unstack().assign(
            queries=rows.groupby(key).query_id.nunique()).to_string())
    print("\nMean milliseconds on listing queries")
    print(rows[rows.category == "listing"].groupby("mode").latency_ms.mean())
    print("\nLatency percentiles in ms")
    print(groups.latency_ms.quantile([.50, .90, .95, .99]).unstack())


if __name__ == "__main__":
    main()
