from retrieval_platform.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_ranking_metrics() -> None:
    relevant = {"a": 1, "b": 1}
    ranked = ["x", "b", "a"]

    assert recall_at_k(relevant, ranked, 1) == 0
    assert recall_at_k(relevant, ranked, 2) == 0.5
    assert mrr_at_k(relevant, ranked, 10) == 0.5
    assert round(ndcg_at_k(relevant, ranked, 10), 3) == 0.693
