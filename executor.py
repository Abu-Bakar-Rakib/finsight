"""Safe numerical executor for FinQA reasoning programs.

FinQA program syntax (verified against the official dev split, 2026-12-15):
    divide(637, const_5)
    subtract(193.5, const_100), divide(#0, const_100)
    divide(6.9%, const_100), add(const_1, #0), exp(#1, 10)
    greater(284, 197)                      -> "yes" / "no"
    table_average(currency translation adjustments, none)
    table_sum(total obligations, none)
    table_max(<row name>, none) / table_min(<row name>, none)

Ops seen in dev (883 examples): divide, subtract, add, multiply,
table_average, greater, table_max, table_min, table_sum, exp.
Constants: const_1, const_2, ..., const_100, const_1000, const_1000000,
const_m1 (= -1).  References #0, #1, ... point at earlier step results.

Safety: this is a hand-written parser + whitelist interpreter.
No eval(), no exec(), no attribute access, no imports from program text.
Anything outside the whitelist raises ProgramError.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = ["ProgramError", "Step", "ExecutionResult", "parse_program",
           "execute_program", "parse_number", "CONSTANTS", "OPS"]


class ProgramError(ValueError):
    """Raised for any invalid / unsafe / unexecutable program."""


CONSTANTS = {
    "const_1": 1.0, "const_2": 2.0, "const_3": 3.0, "const_4": 4.0,
    "const_5": 5.0, "const_6": 6.0, "const_7": 7.0, "const_8": 8.0,
    "const_9": 9.0, "const_10": 10.0, "const_100": 100.0,
    "const_1000": 1000.0, "const_1000000": 1000000.0, "const_m1": -1.0,
}

OPS = {"add", "subtract", "multiply", "divide", "exp", "greater",
       "table_max", "table_min", "table_sum", "table_average"}
TABLE_OPS = {"table_max", "table_min", "table_sum", "table_average"}

MAX_STEPS = 20
MAX_ABS_VALUE = 1e18


@dataclass
class Step:
    op: str
    args: list[str]          # raw argument strings, as written
    result: Any = None       # float, or "yes"/"no" for greater()


@dataclass
class ExecutionResult:
    program: str
    steps: list[Step] = field(default_factory=list)
    answer: Any = None       # float | "yes" | "no"

    def trace(self) -> list[str]:
        return [f"#{i} {s.op}({', '.join(s.args)}) = {s.result}"
                for i, s in enumerate(self.steps)]


# ---------------------------------------------------------------- parsing
_STEP_RE = re.compile(r"^\s*([a-z_]+)\s*\((.*)\)\s*$", re.DOTALL)


def _split_steps(program: str) -> list[str]:
    """Split on top-level commas:  add(1, 2), divide(#0, const_100)."""
    if not isinstance(program, str) or not program.strip():
        raise ProgramError("empty program")
    if len(program) > 2000:
        raise ProgramError("program too long")
    # Reject anything that could smuggle code / attribute access.
    if re.search(r"[;=\[\]{}'\"`\\]|__|\bimport\b|\beval\b|\bexec\b", program):
        raise ProgramError("forbidden characters in program")
    steps, depth, cur = [], 0, ""
    for ch in program.strip().rstrip("."):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ProgramError("unbalanced parentheses")
        if ch == "," and depth == 0:
            steps.append(cur.strip()); cur = ""
        else:
            cur += ch
    if depth != 0:
        raise ProgramError("unbalanced parentheses")
    if cur.strip():
        steps.append(cur.strip())
    if not steps or len(steps) > MAX_STEPS:
        raise ProgramError(f"step count must be 1..{MAX_STEPS}")
    return steps


def parse_program(program: str) -> list[Step]:
    steps = []
    for raw in _split_steps(program):
        m = _STEP_RE.match(raw)
        if not m:
            raise ProgramError(f"cannot parse step: {raw!r}")
        op, arg_str = m.group(1), m.group(2).strip()
        if op not in OPS:
            raise ProgramError(f"unknown op: {op!r}")
        if op in TABLE_OPS:
            # table_average(<row name words>, none) - row name may contain
            # spaces/commas are not expected; last arg must be 'none'.
            parts = [p.strip() for p in arg_str.rsplit(",", 1)]
            if len(parts) != 2 or parts[1].lower() != "none" or not parts[0]:
                raise ProgramError(f"{op} expects (<row name>, none), got {arg_str!r}")
            args = parts
        else:
            args = [a.strip() for a in arg_str.split(",")]
            if len(args) != 2 or not all(args):
                raise ProgramError(f"{op} expects exactly 2 args, got {arg_str!r}")
        steps.append(Step(op=op, args=args))
    return steps


# ---------------------------------------------------------------- numbers
_NUM_RE = re.compile(
    r"^\$?\s*(-?[\d,]*\.?\d+)\s*(%|million|billion|thousand)?$", re.IGNORECASE)


def parse_number(text: Any) -> Optional[float]:
    """Parse a FinQA cell / argument into float, or None if not numeric.

    Handles: 637, -0.3, $ 2457, 6.9% (-> 0.069; verified against gold
    exe_ans on the full dev split - FinQA executes % as a fraction,
    even in divide(6.9%, const_100)), (0.3) / $-6129 (6129) accounting
    negatives, duplicated cells like '11.4% ( 11.4 % )', 1,234.5,
    const_100. #0 is NOT handled here (needs step results).
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    if not isinstance(text, str):
        return None
    s = text.strip().lower()
    if s in CONSTANTS:
        return CONSTANTS[s]
    if s in ("", "none", "-", "—", "n/a"):
        return None
    # Accounting style: "$ -6129 ( 6129 )" or "( 0.3 )" -> negative.
    negative = False
    m = re.match(r"^\$?\s*-\s*[\d,]*\.?\d+\s*\(\s*[\d,]*\.?\d+\s*\)$", s)
    if m:
        negative = True
        s = re.sub(r"\(.*\)", "", s).strip()
    elif re.match(r"^\(\s*\$?\s*[\d,]*\.?\d+\s*\)$", s):
        negative = True
        s = s.strip("() ").strip()
    elif re.match(r"^\$?\s*-?[\d,]*\.?\d+\s*%?\s*\(.*\)$", s):
        # Duplicated cell: '11.4% ( 11.4 % )' -> keep the leading value.
        s = re.sub(r"\(.*\)", "", s).strip()
    m = _NUM_RE.match(s.replace("$", "").strip())
    if not m:
        return None
    try:
        val = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    suffix = (m.group(2) or "").lower()
    if suffix == "thousand":
        val *= 1e3
    elif suffix == "million":
        val *= 1e6
    elif suffix == "billion":
        val *= 1e9
    if suffix == "%":
        val /= 100.0  # FinQA gold execution semantics (verified on dev)
    return -abs(val) if negative else val


def _resolve(arg: str, results: list[Any]) -> float:
    a = arg.strip()
    if a.startswith("#"):
        if not re.fullmatch(r"#\d+", a):
            raise ProgramError(f"bad reference: {arg!r}")
        idx = int(a[1:])
        if idx >= len(results):
            raise ProgramError(f"reference {a} before it is computed")
        val = results[idx]
        if not isinstance(val, (int, float)):
            raise ProgramError(f"reference {a} is not numeric ({val!r})")
        return float(val)
    val = parse_number(a)
    if val is None:
        raise ProgramError(f"non-numeric argument: {arg!r}")
    return val


def _table_row_values(row_name: str, table: Optional[Sequence[Sequence[Any]]]) -> list[float]:
    if not table:
        raise ProgramError("table op requires a table, none provided")
    target = re.sub(r"\s+", " ", row_name.strip().lower())
    best, best_score = None, 0.0
    for row in table[1:] if len(table) > 1 else table:  # skip header row
        if not row:
            continue
        label = re.sub(r"\s+", " ", str(row[0]).strip().lower())
        if label == target:
            best, best_score = row, 1.0
            break
        # token-overlap fallback (model may paraphrase row name slightly)
        t_tokens, l_tokens = set(target.split()), set(label.split())
        if t_tokens and l_tokens:
            score = len(t_tokens & l_tokens) / len(t_tokens | l_tokens)
            if score > best_score:
                best, best_score = row, score
    if best is None or best_score < 0.5:
        raise ProgramError(f"table row not found: {row_name!r}")
    values = [v for v in (parse_number(c) for c in best[1:]) if v is not None]
    if not values:
        raise ProgramError(f"table row {row_name!r} has no numeric cells")
    return values


# ---------------------------------------------------------------- execute
def execute_program(program: str,
                    table: Optional[Sequence[Sequence[Any]]] = None) -> ExecutionResult:
    """Execute a FinQA program safely. Raises ProgramError on any problem."""
    steps = parse_program(program)
    results: list[Any] = []
    for step in steps:
        if step.op in TABLE_OPS:
            vals = _table_row_values(step.args[0], table)
            if step.op == "table_max":
                result: Any = max(vals)
            elif step.op == "table_min":
                result = min(vals)
            elif step.op == "table_sum":
                result = sum(vals)
            else:  # table_average
                result = sum(vals) / len(vals)
        else:
            a = _resolve(step.args[0], results)
            b = _resolve(step.args[1], results)
            if step.op == "add":
                result = a + b
            elif step.op == "subtract":
                result = a - b
            elif step.op == "multiply":
                result = a * b
            elif step.op == "divide":
                if b == 0:
                    raise ProgramError("division by zero")
                result = a / b
            elif step.op == "exp":
                if abs(b) > 100 or (a < 0 and b != int(b)):
                    raise ProgramError("exp out of safe range")
                result = a ** b
            elif step.op == "greater":
                result = "yes" if a > b else "no"
            else:  # pragma: no cover - parse_program already whitelists
                raise ProgramError(f"unknown op {step.op}")
        if isinstance(result, float):
            if not math.isfinite(result) or abs(result) > MAX_ABS_VALUE:
                raise ProgramError("result out of safe range")
        step.result = result
        results.append(result)
    return ExecutionResult(program=program, steps=steps,
                           answer=results[-1] if results else None)
