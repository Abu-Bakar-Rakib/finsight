"""Pure-Python BM25 evidence retrieval over FinQA text + table rows.

No heavy dependencies: runs on a weak laptop and inside Kaggle/Streamlit.
Evidence units mirror FinQA gold_inds keys: text_i / table_i, so
Recall@k against gold evidence is directly measurable.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = ["Evidence", "BM25Retriever", "build_evidence", "tokenize",
           "evidence_recall_at_k"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or",
         "is", "are", "was", "were", "what", "how", "much", "many"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(str(text).lower()) if t not in _STOP]


@dataclass
class Evidence:
    id: str            # e.g. "text_3" / "table_2" (FinQA gold_inds style)
    text: str
    kind: str          # "text" | "table"
    score: float = 0.0


def _table_row_text(header: Sequence, row: Sequence) -> str:
    """Serialize a table row the way FinQA gold evidence reads:
    'the canada of total ( mmboe ) is 60 ; ...'"""
    label = str(row[0]).strip() if row else ""
    parts = []
    for col, cell in zip(header[1:], row[1:]):
        parts.append(f"the {label} of {str(col).strip()} is {str(cell).strip()}")
    return " ; ".join(parts) + (" ;" if parts else "")


def build_evidence(pre_text: Sequence[str] = (),
                   post_text: Sequence[str] = (),
                   table: Optional[Sequence[Sequence]] = None) -> list[Evidence]:
    """Build evidence units. NOTE FinQA gold_inds index text across
    pre_text+post_text combined in some releases and table rows including
    the header offset; we keep our own stable ids (text_i over
    pre+post, table_i over data rows, i starting at 1 to match gold
    table_1 = first data row) and evaluate recall by id overlap where
    gold ids are available. See evaluate.py for the caveat."""
    ev: list[Evidence] = []
    for i, sent in enumerate(list(pre_text) + list(post_text)):
        if str(sent).strip() and str(sent).strip() != ".":
            ev.append(Evidence(id=f"text_{i}", text=str(sent).strip(), kind="text"))
    if table and len(table) > 1:
        header = table[0]
        for i, row in enumerate(table[1:], start=1):
            ev.append(Evidence(id=f"table_{i}",
                               text=_table_row_text(header, row), kind="table"))
    return ev


class BM25Retriever:
    """Okapi BM25 (k1=1.5, b=0.75), standard Robertson idf."""

    def __init__(self, evidence: Sequence[Evidence], k1: float = 1.5, b: float = 0.75):
        self.evidence = list(evidence)
        self.k1, self.b = k1, b
        self._docs = [tokenize(e.text) for e in self.evidence]
        self._tf = [Counter(d) for d in self._docs]
        self._len = [len(d) for d in self._docs]
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter = Counter()
        for d in self._docs:
            df.update(set(d))
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                     for t, c in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[Evidence]:
        if not self.evidence or top_k <= 0:
            return []
        q_tokens = tokenize(query)
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            dl = self._len[i] or 1
            for t in q_tokens:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self._idf.get(t, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avg_len or 1))
                score += idf * (f * (self.k1 + 1)) / denom
            scored.append((score, i))
        scored.sort(reverse=True)
        out = []
        for score, i in scored[:top_k]:
            e = self.evidence[i]
            out.append(Evidence(id=e.id, text=e.text, kind=e.kind,
                                score=round(score, 4)))
        return out


def evidence_recall_at_k(retrieved_ids: Sequence[str],
                         gold_ids: Sequence[str], k: int = 5) -> Optional[float]:
    """|retrieved[:k] ∩ gold| / |gold|; None when no gold evidence."""
    gold = set(gold_ids)
    if not gold:
        return None
    return len(set(retrieved_ids[:k]) & gold) / len(gold)
