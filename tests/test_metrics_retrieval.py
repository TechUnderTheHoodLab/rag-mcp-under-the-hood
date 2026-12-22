import numpy as np
import pytest

from rag_mcp_lab.metrics import fact_hit, first_hit, metrics, popcount_sim, ranks_of, score, topk_overlap
from rag_mcp_lab.retrieval import rrf, tokenize_codes, tokenize_docs


def test_metrics_values():
    m = metrics([1, 2, None, 6])
    assert m["recall1"] == 0.25
    assert m["recall5"] == 0.5
    assert m["mrr10"] == round((1 + 0.5 + 1 / 6) / 4, 3)
    assert m["ndcg10"] == round((1 + 1 / np.log2(3) + 1 / np.log2(7)) / 4, 3)


def test_metrics_subset():
    assert metrics([1, None, 1], idx=[0, 2])["recall1"] == 1.0


def test_first_hit_and_ranks():
    assert first_hit([3, 1, 2], [False, True, False, False]) == 2
    assert first_hit([0], [False]) is None
    assert ranks_of([[1, 0], [0, 1]], [[True, False], [True, False]]) == [2, 1]


def test_score_from_matrix():
    S = np.array([[0.1, 0.9], [0.8, 0.2]])
    s = score(S, [[False, True], [False, True]])
    assert s["ranks"] == [1, 2]
    assert s["recall1"] == 0.5


def test_fact_hit_accepts_tuple_and_ignores_case():
    assert fact_hit("Hold the PINHOLE button", "pinhole")
    assert fact_hit("abc", ("x", "B"))
    assert not fact_hit("abc", "d")


def test_rrf_prefers_items_ranked_high_by_both():
    fused = rrf([[[0, 1, 2]], [[1, 0, 2]]], k=60)[0]
    assert set(fused[:2]) == {0, 1}
    assert fused[2] == 2


def test_rrf_depth_limits_candidates():
    assert list(rrf([[[5, 6, 7]]], depth=2)[0]) == [5, 6]


def test_tokenizers():
    assert tokenize_docs("Set shared_buffers = 25%") == ["set", "shared_buffers", "25"]
    assert tokenize_codes("NX-4200 firmware 3.8.2!") == ["nx-4200", "firmware", "3.8.2"]


def test_topk_overlap_and_popcount():
    A = np.array([[3.0, 2.0, 1.0]])
    assert topk_overlap(A, A, k=2) == 1.0
    q = np.packbits(np.array([[1, 0, 1, 0, 1, 0, 1, 0]], dtype=bool), axis=1)
    assert popcount_sim(q, q, 8)[0, 0] == 8
    assert popcount_sim(q, ~q, 8)[0, 0] == 0


@pytest.mark.parametrize("n", [1, 5])
def test_metrics_all_hits(n):
    assert metrics([1] * n) == {"recall1": 1.0, "recall5": 1.0, "mrr10": 1.0, "ndcg10": 1.0}
