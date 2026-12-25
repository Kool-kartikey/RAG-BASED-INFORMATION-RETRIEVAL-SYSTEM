"""
Publication-grade IR metrics, clustered paired bootstrap CIs,
family-level Wilcoxon/permutation tests, Holm-Bonferroni correction,
power analysis, and inter-annotator agreement (Cohen's / Fleiss' kappa).
"""

import math
import numpy as np
from scipy import stats


def compute_ir_metrics(retrieved_ids: list, relevant_set: set, ks=(1, 3, 5, 10)) -> dict:
    """Compute Hit@K, MRR@5/10, Precision@5/10, Recall@5/10, MAP@10, nDCG@5/10."""
    out = {}
    max_k = max(ks)
    hits = [1 if cid in relevant_set else 0 for cid in retrieved_ids[:max_k]]

    for k in ks:
        out[f"hit@{k}"] = 1.0 if any(hits[:k]) else 0.0

    for k in (5, 10):
        mrr = 0.0
        for rank, h in enumerate(hits[:k], start=1):
            if h == 1:
                mrr = 1.0 / rank
                break
        out[f"mrr@{k}"] = mrr

        rel_ret = sum(hits[:k])
        out[f"precision@{k}"] = rel_ret / float(k)
        out[f"recall@{k}"] = (rel_ret / float(len(relevant_set))) if relevant_set else 0.0

        dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits[:k], start=1))
        ideal_len = min(k, len(relevant_set))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
        out[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    # MAP@10
    ap_sum = 0.0
    rel_seen = 0
    for rank, h in enumerate(hits[:10], start=1):
        if h == 1:
            rel_seen += 1
            ap_sum += rel_seen / float(rank)
    denom = min(10, len(relevant_set))
    out["map@10"] = (ap_sum / float(denom)) if denom > 0 else 0.0
    return out


def aggregate_by_family(scores: list, family_ids: list) -> tuple:
    """Average query scores within each semantic_family_id to remove intra-family correlation."""
    fam_map = {}
    for s, f in zip(scores, family_ids):
        fam_map.setdefault(f, []).append(float(s))
    fams = sorted(fam_map.keys())
    fam_means = np.array([np.mean(fam_map[f]) for f in fams], dtype=float)
    return fams, fam_means


def clustered_bootstrap_ci(scores_a: list, scores_b: list, family_ids: list, n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Paired cluster bootstrap over semantic_family_id for delta = mean(B) - mean(A).
    Returns mean_a, mean_b, delta, 95% CI [ci_low, ci_high], and Cohen's d (paired).
    """
    _, fam_a = aggregate_by_family(scores_a, family_ids)
    _, fam_b = aggregate_by_family(scores_b, family_ids)
    diff = fam_b - fam_a
    n_fam = len(diff)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_fam, size=n_fam)
        boot_deltas[i] = np.mean(diff[idx])

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    sd_diff = float(np.std(diff, ddof=1)) if n_fam > 1 else 0.0
    cohens_d = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0

    # Paired Wilcoxon signed-rank on family means
    non_zero = diff[np.abs(diff) > 1e-12]
    if len(non_zero) >= 5:
        _, p_wilcoxon = stats.wilcoxon(non_zero)
    else:
        p_wilcoxon = 1.0

    return {
        "n_families": int(n_fam),
        "mean_a": round(float(np.mean(fam_a)), 4),
        "mean_b": round(float(np.mean(fam_b)), 4),
        "delta": round(float(np.mean(diff)), 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "cohens_d": round(cohens_d, 4),
        "p_value_wilcoxon": float(p_wilcoxon),
    }


def holm_bonferroni(p_values: list) -> list:
    """Apply Holm-Bonferroni step-down correction for multiple comparisons."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def required_families_for_power(pilot_diff: np.ndarray, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Estimate required semantic families for 80% power from pilot paired differences."""
    n = len(pilot_diff)
    sd = float(np.std(pilot_diff, ddof=1)) if n > 1 else 0.0
    mean_d = float(abs(np.mean(pilot_diff)))
    if sd < 1e-9 or mean_d < 1e-9:
        return {"pilot_families": n, "effect_d": 0.0, "required_families_80pct": None}
    d = mean_d / sd
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    req_n = math.ceil(((z_alpha + z_beta) / d) ** 2)
    return {"pilot_families": n, "effect_d": round(d, 4), "required_families_80pct": int(req_n)}


def cohens_kappa(y1: list, y2: list) -> float:
    """Compute Cohen's kappa for two raters on categorical labels."""
    assert len(y1) == len(y2) and len(y1) > 0
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    p_o = sum(1 for a, b in zip(y1, y2) if a == b) / float(n)
    p_e = sum((y1.count(lbl) / n) * (y2.count(lbl) / n) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)
