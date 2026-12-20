"""Tests of the hand-written components (BM25, RRF, agent tools) — offline."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from finagent.bm25 import BM25, tokenize  # noqa: E402
from finagent.rrf import rrf  # noqa: E402


def test_tokenize_joins_thousands():
    assert "130497" in tokenize("Revenue was $130,497 million")


def test_bm25_rare_term_wins():
    docs = ["revenue revenue revenue revenue", "data center revenue grew", "gaming segment"]
    bm = BM25(docs)
    assert bm.top("data center", 1) == [1]
    assert bm.top("gaming", 3) == [2]


def test_bm25_filter_before_ranking():
    bm = BM25(["nvidia revenue", "apple revenue"])
    assert bm.top("revenue", 2, allowed={1}) == [1]


def test_rrf_second_twice_beats_first_once():
    fused = rrf([[1, 2, 3], [4, 2, 5]])
    assert fused[0] == 2


def test_compute_ratio_and_export_gate(tmp_path, monkeypatch):
    import finagent.agent as ag
    monkeypatch.setattr(ag, "EXPORT_DIR", tmp_path)
    a = ag.Agent(llm=None)
    a.blocked_actions = 0
    assert json.loads(a._compute_ratio(110, 100, "growth_percent"))["result_percent"] == 10.0
    assert json.loads(a._export_note("t", "c"))["status"] == "refused_by_user"   # denied by default
    assert a.blocked_actions == 1 and not list(tmp_path.iterdir())
    a.confirm = lambda t, c: True
    assert json.loads(a._export_note("t", "c"))["status"] == "exported"
    assert json.loads(a._export_note("t", "c"))["status"] == "already_exported"  # idempotent
