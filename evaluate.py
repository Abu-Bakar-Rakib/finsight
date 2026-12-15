"""Evaluation: answer/execution accuracy, program exact match,
evidence Recall@5, invalid program rate, failure analysis.

Baselines (same held-out split for all):
  E1  FLAN-T5-base zero-shot program generation
  E2  Fine-tuned FLAN-T5, direct program (full context, no retrieval)
  E3  BM25 retrieval + fine-tuned FLAN-T5
  E4  BM25 + FLAN-T5 + executor + verifier   <- full FinSight system

E1-E4 differ only in how the program is produced; scoring here is shared.
A predictor is any callable: example -> {"program": str|None,
"retrieved_ids": [...], "direct_answer": ...}.  Gold-program and
retrieval-only predictors are included so the harness itself is testable
without a trained model (gold must score ~100% execution accuracy -
if it doesn't, the executor/harness is wrong, not the model).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from data import FinQAExample, load_split
from executor import ProgramError, execute_program
from retrieval import BM25Retriever, build_evidence, evidence_recall_at_k

__all__ = ["answers_match", "normalize_program", "evaluate_predictor",
           "gold_predictor", "retrieval_only_predictor", "FAILURE_CATEGORIES"]

FAILURE_CATEGORIES = ("retrieval_failure", "invalid_program",
                      "wrong_operation", "wrong_operand",
                      "execution_failure", "other")


def answers_match(pred, gold, rel_tol: float = 1e-3, abs_tol: float = 1e-4) -> bool:
    """Numeric tolerance match; yes/no exact. FinQA exe_ans is float or
    'yes'/'no'. Percentages: gold exe_ans is already the executed value
    (e.g. 0.935 for 93.5%), so compare executed values, not strings."""
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred).strip().lower() == str(gold).strip().lower()
    try:
        p, g = float(pred), float(gold)
    except (TypeError, ValueError):
        return False
    return abs(p - g) <= max(abs_tol, rel_tol * abs(g))


def normalize_program(program: Optional[str]) -> str:
    if not program:
        return ""
    return re.sub(r"\s+", "", str(program).strip().rstrip(".")).lower()


def _ops_of(program: str) -> list[str]:
    return re.findall(r"([a-z_]+)\(", program or "")


def _numbers_of(program: str) -> list[str]:
    return re.findall(r"-?\d+\.?\d*%?", program or "")


def classify_failure(example: FinQAExample, pred_program: Optional[str],
                     retrieved_ids: list, error: Optional[str]) -> str:
    if error and "table row not found" in error:
        return "retrieval_failure"
    if not pred_program or (error and "parse" in error) or \
            (error and ("unknown op" in error or "forbidden" in error)):
        return "invalid_program"
    if example.gold_evidence_ids and retrieved_ids and \
            not (set(retrieved_ids[:5]) & set(example.gold_evidence_ids)):
        return "retrieval_failure"
    if _ops_of(pred_program) != _ops_of(example.program):
        return "wrong_operation"
    if _numbers_of(pred_program) != _numbers_of(example.program):
        return "wrong_operand"
    if error:
        return "execution_failure"
    return "other"


@dataclass
class EvalReport:
    n: int = 0
    execution_accuracy: float = 0.0
    answer_accuracy: float = 0.0
    program_exact_match: float = 0.0
    invalid_program_rate: float = 0.0
    evidence_recall_at_5: Optional[float] = None
    failures: Counter = field(default_factory=Counter)
    failure_examples: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"n": self.n,
                "execution_accuracy": round(self.execution_accuracy, 4),
                "answer_accuracy": round(self.answer_accuracy, 4),
                "program_exact_match": round(self.program_exact_match, 4),
                "invalid_program_rate": round(self.invalid_program_rate, 4),
                "evidence_recall_at_5": (None if self.evidence_recall_at_5 is None
                                         else round(self.evidence_recall_at_5, 4)),
                "failures": dict(self.failures)}


def evaluate_predictor(examples: list[FinQAExample],
                       predictor: Callable[[FinQAExample], dict],
                       max_failure_examples: int = 50) -> EvalReport:
    report = EvalReport(n=len(examples))
    if not examples:
        return report
    exec_ok = ans_ok = exact = invalid = 0
    recalls = []
    for ex in examples:
        out = predictor(ex) or {}
        program = out.get("program")
        retrieved_ids = out.get("retrieved_ids") or []
        recall = evidence_recall_at_k(retrieved_ids, ex.gold_evidence_ids, k=5)
        if recall is not None:
            recalls.append(recall)
        if normalize_program(program) == normalize_program(ex.program) and program:
            exact += 1
        error, pred_answer = None, out.get("direct_answer")
        if program:
            try:
                pred_answer = execute_program(program, table=ex.table).answer
            except ProgramError as e:
                error = str(e)
                invalid += 1
        else:
            invalid += 1
            error = "no program produced"
        correct = error is None and answers_match(pred_answer, ex.exe_ans)
        if correct:
            exec_ok += 1
            ans_ok += 1
        else:
            cat = classify_failure(ex, program, retrieved_ids, error)
            report.failures[cat] += 1
            if len(report.failure_examples) < max_failure_examples:
                report.failure_examples.append({
                    "id": ex.id, "question": ex.question,
                    "gold_program": ex.program, "pred_program": program,
                    "gold_answer": ex.exe_ans, "pred_answer": pred_answer,
                    "error": error, "category": cat})
    n = len(examples)
    report.execution_accuracy = exec_ok / n
    report.answer_accuracy = ans_ok / n
    report.program_exact_match = exact / n
    report.invalid_program_rate = invalid / n
    report.evidence_recall_at_5 = (sum(recalls) / len(recalls)) if recalls else None
    return report


# ------------------------------------------------------------- predictors
def gold_predictor(example: FinQAExample) -> dict:
    """Sanity ceiling: gold program + gold evidence. Must score ~100%."""
    return {"program": example.program,
            "retrieved_ids": list(example.gold_evidence_ids)}


def retrieval_only_predictor(top_k: int = 5):
    """BM25 evidence, no model: program is None (honest - retrieval alone
    cannot answer). Use to measure Recall@5 in isolation."""
    def predict(example: FinQAExample) -> dict:
        ev = build_evidence(example.pre_text, example.post_text, example.table)
        hits = BM25Retriever(ev).search(example.question, top_k=top_k)
        return {"program": None, "retrieved_ids": [h.id for h in hits],
                "evidence": [h.text for h in hits]}
    return predict


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="FinSight evaluation harness")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-dir", default="data/finqa")
    ap.add_argument("--predictor", default="gold",
                    choices=["gold", "retrieval"],
                    help="gold = harness sanity check; retrieval = Recall@5 only. "
                         "Model predictors plug in via train_kaggle.py --evaluate.")
    ap.add_argument("--out", default=None, help="write JSON report here")
    args = ap.parse_args()
    examples = load_split(args.split, args.data_dir, limit=args.limit)
    predictor = gold_predictor if args.predictor == "gold" else retrieval_only_predictor()
    report = evaluate_predictor(examples, predictor)
    print(json.dumps(report.to_dict(), indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {**report.to_dict(), "failure_examples": report.failure_examples},
            indent=2, default=str))
        print("wrote", args.out)
