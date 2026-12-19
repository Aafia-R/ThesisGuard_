"""
Retrieval evaluation metrics (deterministic, no AI).

Relevance is defined by GOLD SPANS (exact sentences located in the canonical
page text), never by chunk ids, so gold sets survive chunker changes:
  gain 2  the chunk's segments overlap a gold span
  gain 1  the chunk is in the same region (section) as a gain-2 chunk
  gain 0  otherwise

Metrics over one ranked list of gains:
  Recall@K   1 if any gain-2 chunk is in the top K, else 0 (averaged over queries)
  MRR@K      1 / rank of the first gain-2 chunk within the top K, else 0
  nDCG@K     DCG = sum(gain / log2(rank + 1)); normalised by the ideal ordering
             of all relevant chunks of that document

Results on synthetic theses are sanity checks only; they do not measure
quality on real theses (README: quality gate G1).
"""

import math


def gains_for(chunks, gold_spans) -> list[int]:
    """`chunks`: objects with .segments and .region_position; gold_spans: (page, start, end)."""
    strong = set()
    for index, chunk in enumerate(chunks):
        for page, start, end in chunk.segments:
            if any(page == g_page and start < g_end and g_start < end for g_page, g_start, g_end in gold_spans):
                strong.add(index)
    regions = {chunks[index].region_position for index in strong}
    return [2 if index in strong else (1 if chunk.region_position in regions else 0)
            for index, chunk in enumerate(chunks)]


def recall_at(ranked_gains: list[int], k: int) -> float:
    return 1.0 if any(gain == 2 for gain in ranked_gains[:k]) else 0.0


def mrr_at(ranked_gains: list[int], k: int) -> float:
    for rank, gain in enumerate(ranked_gains[:k], start=1):
        if gain == 2:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked_gains: list[int], all_gains: list[int], k: int) -> float:
    def dcg(gains):
        return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))
    ideal = dcg(sorted(all_gains, reverse=True))
    return dcg(ranked_gains) / ideal if ideal > 0 else 0.0


def summarise(rows: list[dict], ks=(1, 3, 5, 10)) -> dict:
    """rows: {"category", "ranked_gains", "all_gains"} per query -> metrics per category."""
    out = {}
    for category in sorted({row["category"] for row in rows}):
        selected = [row for row in rows if row["category"] == category]
        n = len(selected)
        metrics = {"queries": n}
        for k in ks:
            metrics[f"recall@{k}"] = round(sum(recall_at(r["ranked_gains"], k) for r in selected) / n, 3)
        metrics["mrr@10"] = round(sum(mrr_at(r["ranked_gains"], 10) for r in selected) / n, 3)
        metrics["ndcg@10"] = round(sum(ndcg_at(r["ranked_gains"], r["all_gains"], 10) for r in selected) / n, 3)
        out[category] = metrics
    return out
