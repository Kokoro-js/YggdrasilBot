import pytest

from yggdrasil.domain.memory.search import rrf_fuse


def test_rrf_scores_and_order() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["c", "a"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert [key for key, _ in fused] == ["a", "c", "b"]


def test_rrf_ties_keep_first_seen_order_and_empty_inputs() -> None:
    assert [key for key, _ in rrf_fuse([["p"], ["q"]])] == ["p", "q"]
    assert rrf_fuse([[], []]) == []
