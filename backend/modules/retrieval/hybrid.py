"""
Hybrid ranking: BM25 (exact words) + embeddings (meaning), merged with
Reciprocal Rank Fusion (RRF; Cormack, Clarke & Buettcher, SIGIR 2009).

Why RRF: a BM25 score (e.g. 7.3) and a cosine similarity (e.g. 0.71) are on
different scales and cannot be added. RRF ignores the raw scores and uses only
each chunk's RANK in each list:

    rrf(chunk) = sum over lists of  1 / (K + rank_in_that_list)

A chunk missing from a list contributes nothing for that list. K = 60 is the
value from the original paper (not tuned here); it keeps rank 1 from dominating.

Worked example (K = 60):
    BM25 order:      A, B, C          dense order:  C, A, D
    A = 1/61 + 1/62 = 0.03252
    C = 1/63 + 1/61 = 0.03227
    B = 1/62        = 0.01613
    D = 1/63        = 0.01587
    fused order:     A, C, B, D   (A and C are found by both methods)
"""

RRF_K = 60
# Dense list length: only the top chunks by cosine take part (fixed, not tuned).
# BM25 contributes every chunk that shares at least one query word.
DENSE_TOP_N = 20


def cosine_ranking(query_vector, chunk_vectors, allowed: list[int]) -> list[tuple[int, float]]:
    """(position, cosine) for the allowed chunk positions, best first, at most DENSE_TOP_N.
    Vectors are length-normalised, so cosine = dot product."""
    if chunk_vectors is None or not allowed:
        return []
    similarities = chunk_vectors[allowed] @ query_vector
    pairs = [(position, float(similarity)) for position, similarity in zip(allowed, similarities)]
    pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    return pairs[:DENSE_TOP_N]


def reciprocal_rank_fusion(*rankings: list, k: int = RRF_K) -> list[tuple[object, float]]:
    """Each ranking is a list of ids, best first. Returns (id, fused score), best first;
    ties keep the order of first appearance."""
    scores: dict = {}
    first_seen: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))
