"""FinQA data: download, load, serialize. Splits are preserved exactly.

Official dataset: https://github.com/czyssrs/FinQA (EMNLP 2021)
  train 6,251 / dev 883 / test 1,147 = 8,281 examples (paper numbers;
  verified dev=883 by direct download 2026-12-15).
Files are large (train.json ~74 MB) - they are downloaded to data/
(git-ignored), never committed to this repo.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from retrieval import build_evidence

__all__ = ["FinQAExample", "download_finqa", "load_split", "iter_examples",
           "serialize_input", "serialize_table", "SPLITS", "BASE_URL"]

BASE_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset"
SPLITS = ("train", "dev", "test")
DEFAULT_DIR = Path(os.environ.get("FINSIGHT_DATA_DIR", "data/finqa"))


@dataclass
class FinQAExample:
    id: str
    question: str
    program: str
    exe_ans: object          # float | "yes" | "no"
    answer: str
    pre_text: list
    post_text: list
    table: list
    gold_evidence_ids: list

    @classmethod
    def from_raw(cls, raw: dict) -> "FinQAExample":
        qa = raw.get("qa", {})
        return cls(
            id=str(raw.get("id", "")),
            question=qa.get("question", ""),
            program=qa.get("program", ""),
            exe_ans=qa.get("exe_ans"),
            answer=str(qa.get("answer", "")),
            pre_text=raw.get("pre_text", []) or [],
            post_text=raw.get("post_text", []) or [],
            table=raw.get("table", []) or [],
            gold_evidence_ids=sorted((qa.get("gold_inds") or {}).keys()),
        )


def download_finqa(data_dir: Path | str = DEFAULT_DIR,
                   splits: tuple = SPLITS) -> dict[str, Path]:
    """Download missing split files. Returns {split: path}."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}, expected {SPLITS}")
        path = data_dir / f"{split}.json"
        if not path.exists() or path.stat().st_size == 0:
            url = f"{BASE_URL}/{split}.json"
            print(f"downloading {url} -> {path}")
            urllib.request.urlretrieve(url, path)
        out[split] = path
    return out


def load_split(split: str, data_dir: Path | str = DEFAULT_DIR,
               limit: Optional[int] = None) -> list[FinQAExample]:
    path = Path(data_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python data.py --download  "
            f"(or download_finqa()) first. On Kaggle enable Internet.")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    examples = [FinQAExample.from_raw(r) for r in raw]
    return examples[:limit] if limit else examples


def iter_examples(split: str, data_dir: Path | str = DEFAULT_DIR) -> Iterator[FinQAExample]:
    yield from load_split(split, data_dir)


def serialize_table(table: list, max_rows: int = 20) -> str:
    if not table:
        return "(no table)"
    lines = [" | ".join(str(c).strip() for c in row) for row in table[:max_rows]]
    return "\n".join(lines)


def serialize_input(example: FinQAExample, evidence_texts: Optional[list] = None,
                    max_chars: int = 3500) -> str:
    """Model input: question + retrieved evidence (preferred) or full context.

    Training and inference MUST use the same format. Target is the gold
    program string, e.g. 'subtract(193.5, const_100), divide(#0, const_100)'.
    """
    if evidence_texts is None:
        evidence_texts = [e.text for e in build_evidence(
            example.pre_text, example.post_text, example.table)]
    evidence = "\n".join(f"- {t}" for t in evidence_texts)
    text = (f"Question: {example.question}\n"
            f"Evidence:\n{evidence}\n"
            f"Generate a valid FinQA numerical reasoning program using only "
            f"add, subtract, multiply, divide, exp, greater, table_max, "
            f"table_min, table_sum, table_average, const_100-style constants "
            f"and #0-style step references.")
    return text[:max_chars]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="FinQA data helper")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--data-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--check", action="store_true",
                    help="print split sizes + one example (needs download)")
    args = ap.parse_args()
    if args.download:
        print(download_finqa(args.data_dir))
    if args.check:
        for split in SPLITS:
            try:
                exs = load_split(split, args.data_dir)
            except FileNotFoundError as e:
                print(split, "missing:", e); continue
            print(split, len(exs), "| first:", exs[0].question,
                  "| program:", exs[0].program, "| exe_ans:", exs[0].exe_ans)
