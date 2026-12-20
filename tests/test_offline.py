"""Offline tests: no API key, no network."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from finagent.answer import parse_answer  # noqa: E402
import eval as ev  # noqa: E402


def test_parse_answer_handles_fences_and_numbers():
    a = parse_answer('```json\n{"status":"answered","answer":"x","value":"1,234.5","unit":"USD_millions","label":null,"citations":["2",3]}\n```')
    assert a.status == "answered" and a.value == 1234.5 and a.citations == [2, 3]


def test_parse_answer_invalid():
    assert parse_answer("no json here").status == "invalid"
    assert parse_answer('{"status":"maybe"}').status == "invalid"


CASES = {
    "a": {"id": "a", "type": "in_docs", "expected_value": 100.0, "tolerance": 0.01},
    "b": {"id": "b", "type": "multi_step", "expected_value": None, "expected_label": "yes"},
    "c": {"id": "c", "type": "no_answer"},
    "d": {"id": "d", "type": "ambiguous"},
}


def test_scoring_rules():
    ok = ev.is_correct
    assert ok({"status": "answered", "value": "100.9"}, CASES["a"])
    assert not ok({"status": "answered", "value": "102"}, CASES["a"])
    assert not ok({"status": "abstain", "value": ""}, CASES["a"])
    assert ok({"status": "answered", "label": "Yes"}, CASES["b"])
    assert ok({"status": "abstain"}, CASES["c"])
    assert ok({"status": "clarify"}, CASES["d"])


def test_wilson_matches_course_figure():
    lo, hi = ev.wilson(32, 40)          # 80 % on 40 questions: about ±12 points
    assert 0.10 < (hi - lo) / 2 < 0.14


def test_compare_counts():
    a = [{"case_id": "a", "status": "abstain"}, {"case_id": "c", "status": "abstain"}]
    b = [{"case_id": "a", "status": "answered", "value": "100"}, {"case_id": "c", "status": "answered", "value": "1"}]
    c = ev.compare(a, b, CASES)
    assert c["improved"] == ["a"] and c["degraded"] == ["c"]


def test_end_to_end_with_fake_llm(tmp_path):
    out = tmp_path / "results.csv"
    env = {**os.environ, "FINAGENT_FAKE_LLM": "1"}
    subprocess.run([sys.executable, str(ROOT / "run.py"), "--level", "0", "--trials", "2",
                    "--testset", str(ROOT / "data" / "testset.example.jsonl"), "--out", str(out)],
                   check=True, env=env, capture_output=True)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 8 and {r["status"] for r in rows} == {"abstain"}
    r = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--results", str(out),
                        "--testset", str(ROOT / "data" / "testset.example.jsonl")],
                       check=True, capture_output=True, text=True)
    assert "pass^2" in r.stdout
