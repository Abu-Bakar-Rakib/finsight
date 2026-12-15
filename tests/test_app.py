import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app import ask, health

SAMPLE = json.loads((Path(__file__).parent.parent / "examples"
                     / "sample_report.json").read_text())


def test_health():
    h = health()
    assert h["status"] == "ok" and h["service"] == "finsight"
    assert "model_loaded" in h

def test_ask_without_model_does_not_fake_answer():
    r = ask(SAMPLE["question"], SAMPLE["pre_text"], SAMPLE["post_text"],
            SAMPLE["table"])
    if not health()["model_loaded"]:
        assert r["status"] == "model_not_trained"
        assert r["answer"] is None and r["program"] is None
    assert r["evidence"], "retrieval evidence should still be returned"

def test_ask_with_supplied_program_executes_and_labels():
    r = ask(SAMPLE["question"], SAMPLE["pre_text"], SAMPLE["post_text"],
            SAMPLE["table"], program=SAMPLE["example_program"])
    assert r["status"] == "caller_supplied_program"
    assert r["answer"] == 25.0
    assert r["verified"] is True and len(r["trace"]) == 3

def test_ask_invalid_program_reports_error():
    r = ask("q?", [], [], SAMPLE["table"], program="divide(1, 0)")
    assert r["verified"] is False and "zero" in r["execution_error"]
