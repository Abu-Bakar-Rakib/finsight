import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import FinQAExample, serialize_input
from evaluate import (answers_match, evaluate_predictor, gold_predictor,
                      retrieval_only_predictor)
from retrieval import BM25Retriever, build_evidence, evidence_recall_at_k

TABLE = [["metric", "2023", "2024"], ["revenue", "100", "125"],
         ["operating expenses", "60", "66"]]
PRE = ["the company reported revenue growth in 2024 .",
       "weather in dhaka was sunny ."]


def make_example():
    return FinQAExample(
        id="t1", question="what was the percentage increase in revenue?",
        program="subtract(125, 100), divide(#0, 100), multiply(#1, const_100)",
        exe_ans=25.0, answer="25%", pre_text=PRE, post_text=[],
        table=TABLE, gold_evidence_ids=["table_1"])


def test_bm25_finds_revenue_row():
    ev = build_evidence(PRE, [], TABLE)
    hits = BM25Retriever(ev).search("revenue 2024 increase", top_k=3)
    assert hits and hits[0].id in ("table_1", "text_0")
    assert any(h.id == "table_1" for h in hits)

def test_evidence_ids_and_recall():
    ev = build_evidence(PRE, [], TABLE)
    ids = [e.id for e in ev]
    assert "table_1" in ids and "text_0" in ids
    assert evidence_recall_at_k(["table_1", "text_0"], ["table_1"], k=5) == 1.0
    assert evidence_recall_at_k(["text_1"], ["table_1"], k=5) == 0.0
    assert evidence_recall_at_k([], [], k=5) is None

def test_serialize_input_contains_question_and_evidence():
    text = serialize_input(make_example(), ["the revenue of 2024 is 125"])
    assert "percentage increase in revenue" in text
    assert "125" in text

def test_answers_match_tolerance_and_yes_no():
    assert answers_match(0.93501, 0.935)
    assert not answers_match(0.95, 0.935)
    assert answers_match("yes", "yes") and not answers_match("no", "yes")

def test_gold_predictor_scores_perfect():
    report = evaluate_predictor([make_example()], gold_predictor)
    assert report.execution_accuracy == 1.0
    assert report.program_exact_match == 1.0
    assert report.invalid_program_rate == 0.0
    assert report.evidence_recall_at_5 == 1.0

def test_retrieval_only_is_honest_no_answer():
    report = evaluate_predictor([make_example()], retrieval_only_predictor())
    assert report.execution_accuracy == 0.0
    assert report.invalid_program_rate == 1.0  # no program produced
    assert report.evidence_recall_at_5 is not None

def test_failure_classification():
    def bad_predictor(ex):
        return {"program": "add(1, 2)", "retrieved_ids": ["table_1"]}
    report = evaluate_predictor([make_example()], bad_predictor)
    assert report.execution_accuracy == 0.0
    assert sum(report.failures.values()) == 1
    assert report.failure_examples[0]["category"] in (
        "wrong_operation", "wrong_operand")

def test_sample_report_example_executes():
    sample = json.loads((Path(__file__).parent.parent / "examples"
                         / "sample_report.json").read_text())
    from executor import execute_program
    result = execute_program(sample["example_program"], table=sample["table"])
    assert result.answer == sample["expected_answer"]
