"""Real-mode answer extraction and scoring.

Mock mode uses the hash-based `expected_answer` convention; real runs
score the pipeline's final answer against the task's gold answer.
Extraction prefers the explicit `ANSWER: <x>` marker the sink agent is
prompted to emit, then GSM8K-style `#### x`, then the last number in the
text. Comparison is numeric when both sides parse, else normalized-string.
"""

from __future__ import annotations

import re

_ANSWER_RE = re.compile(r"ANSWER:\s*(.+)", re.IGNORECASE)
_GSM8K_RE = re.compile(r"####\s*(.+)")
_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def extract_answer(text: str) -> str:
    """Extract the final answer string from a model output.

    Priority: `ANSWER:` marker > GSM8K `####` > last number > last
    non-empty line (short-answer tasks where the sink emits a bare span —
    without this fallback, correct bare answers score 0; EXP-002).
    """
    for pattern in (_ANSWER_RE, _GSM8K_RE):
        matches = pattern.findall(text)
        if matches:
            return matches[-1].strip().rstrip(".")
    numbers = _NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1].replace(",", "")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:100] if lines else ""


def _as_number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")


def answers_match(final_answer: str, gold: str) -> bool:
    """Exact-match scoring: numeric equality, else normalized containment.

    Yes/no golds (EXP-141 StrategyQA) take a dedicated branch: the
    prediction's LAST yes/no token is compared exactly — plain
    containment would score "unknown" as correct for gold "no".
    Numeric and free-text paths are unchanged.
    """
    pred = extract_answer(final_answer)
    if not pred or not gold:
        return False
    gold_n0 = _normalize(gold)
    if gold_n0 in ("yes", "no"):
        tokens = _YESNO_RE.findall(pred)
        return bool(tokens) and tokens[-1].lower() == gold_n0
    pred_num, gold_num = _as_number(pred), _as_number(gold)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) < 1e-6
    pred_n = _normalize(pred)
    return pred_n == gold_n0 or gold_n0 in pred_n
