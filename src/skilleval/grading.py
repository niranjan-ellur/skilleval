"""Grade a model output against an eval's assertions.

Assertions may be:
  * plain strings  -> graded by an LLM judge (the format in the Agent Skills eval guide)
  * objects        -> graded by code, no judge needed:
        {"type": "contains",     "value": "8443"}
        {"type": "not_contains", "value": "port 80"}
        {"type": "contains_all", "value": ["8443", "release/"]}
        {"type": "contains_any", "value": ["kubectl", "helm"]}
        {"type": "regex",        "value": "release/\\d{4}\\.\\d{2}"}
        {"type": "exact",        "value": "12"}
    Optional keys: "text" (label), "case_sensitive" (default false).
    Exact-match checks are how you test decision values (versions, limits, ports).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .providers import MockLexical, Provider, content_words

JUDGE_PROMPT = """You are grading an AI assistant's answer against assertions.
Require concrete evidence for a PASS; do not give the benefit of the doubt.

Task given to the assistant:
<task>
{task}
</task>

Assistant's answer:
<answer>
{answer}
</answer>

Assertions:
{assertions}

Return ONLY a JSON array with one object per assertion, in order:
[{{"passed": true|false, "evidence": "short quote or reason"}}]"""


def _label(a: Any) -> str:
    if isinstance(a, str):
        return a
    return a.get("text") or f'{a.get("type")}: {a.get("value")!r}'


def grade_code(assertion: dict, output: str) -> tuple[bool, str]:
    kind, value = assertion.get("type"), assertion.get("value")
    cs = assertion.get("case_sensitive", False)
    hay = output if cs else output.lower()

    def norm(v: Any) -> str:
        return str(v) if cs else str(v).lower()

    if kind == "contains":
        ok = norm(value) in hay
        return ok, f"{'found' if ok else 'missing'} {value!r}"
    if kind == "not_contains":
        ok = norm(value) not in hay
        return ok, f"{'absent' if ok else 'present'} {value!r}"
    if kind == "contains_all":
        missing = [v for v in value if norm(v) not in hay]
        return not missing, "all present" if not missing else f"missing {missing}"
    if kind == "contains_any":
        hit = [v for v in value if norm(v) in hay]
        return bool(hit), f"found {hit}" if hit else f"none of {value}"
    if kind == "regex":
        m = re.search(str(value), output, 0 if cs else re.IGNORECASE)
        return bool(m), f"matched {m.group(0)!r}" if m else "no match"
    if kind == "exact":
        ok = norm(output.strip()) == norm(value).strip()
        return ok, "exact match" if ok else f"got {output.strip()[:80]!r}"
    raise ValueError(f"unknown assertion type {kind!r}")


def _heuristic_judge(assertion: str, output: str) -> tuple[bool, str]:
    words = content_words(assertion)
    if not words:
        return False, "assertion has no content words"
    hits = words & content_words(output)
    ratio = len(hits) / len(words)
    return ratio >= 0.6, f"heuristic keyword overlap {ratio:.0%}"


def _parse_json_array(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError("judge returned no JSON array")
    return json.loads(m.group(0))


def grade(task: str, output: str, assertions: list[Any], judge: Provider | None) -> dict:
    results: list[dict | None] = [None] * len(assertions)
    judged: list[int] = []
    for i, a in enumerate(assertions):
        if isinstance(a, dict):
            ok, ev = grade_code(a, output)
            results[i] = {"text": _label(a), "passed": ok, "evidence": ev, "grader": "code"}
        elif judge is None:
            results[i] = {"text": a, "passed": None, "evidence": "no judge configured", "grader": "none"}
        elif isinstance(judge, MockLexical):
            ok, ev = _heuristic_judge(a, output)
            results[i] = {"text": a, "passed": ok, "evidence": ev, "grader": "heuristic"}
        else:
            judged.append(i)

    if judged:
        listing = "\n".join(f"{n + 1}. {assertions[i]}" for n, i in enumerate(judged))
        prompt = JUDGE_PROMPT.format(task=task, answer=output, assertions=listing)
        try:
            verdicts = _parse_json_array(judge.complete("", prompt).text)
        except Exception as exc:  # judge failure should not kill the run
            verdicts = [{"passed": None, "evidence": f"judge error: {exc}"}] * len(judged)
        for n, i in enumerate(judged):
            v = verdicts[n] if n < len(verdicts) else {"passed": None, "evidence": "missing verdict"}
            passed = v.get("passed")
            results[i] = {
                "text": assertions[i],
                "passed": passed if isinstance(passed, bool) else None,
                "evidence": str(v.get("evidence", "")),
                "grader": f"llm:{judge.spec}",
            }

    graded = [r for r in results if r and r["passed"] is not None]
    passed = sum(1 for r in graded if r["passed"])
    return {
        "assertion_results": results,
        "summary": {
            "passed": passed,
            "failed": len(graded) - passed,
            "ungraded": len(results) - len(graded),
            "total": len(results),
            "pass_rate": round(passed / len(graded), 4) if graded else None,
        },
    }
