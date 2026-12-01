"""Run evals across models and arms, write the workspace, aggregate a benchmark."""

from __future__ import annotations

import json
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .grading import grade
from .placebo import build_placebo
from .providers import FatalProviderError, Provider
from .skill import EvalCase, Skill, slug

BASE_SYSTEM = "You are a helpful assistant. Answer the user's request directly and concretely."
ARMS = ("without_skill", "with_skill", "placebo")
EPS = 0.05


def system_prompt(context: str | None) -> str:
    if not context:
        return BASE_SYSTEM
    return f"{BASE_SYSTEM}\n\nThe following skill has been loaded for this task:\n<skill>\n{context}\n</skill>"


@dataclass
class RunConfig:
    skill: Skill
    evals: list[EvalCase]
    models: list[Provider]
    judge: Provider | None = None
    arms: tuple[str, ...] = ARMS
    trials: int = 1
    placebo_source: str | None = None
    baseline_skill: Skill | None = None
    catalog: list[Skill] = field(default_factory=list)
    seed: int = 0
    jobs: int = 4


def next_iteration(workspace: Path) -> Path:
    nums = [int(m.group(1)) for p in workspace.glob("iteration-*") if (m := re.fullmatch(r"iteration-(\d+)", p.name))]
    path = workspace / f"iteration-{max(nums, default=0) + 1}"
    path.mkdir(parents=True)
    return path


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _contexts(cfg: RunConfig) -> dict[str, str | None]:
    ctx: dict[str, str | None] = {}
    for arm in cfg.arms:
        if arm == "without_skill":
            ctx[arm] = None
        elif arm == "with_skill":
            ctx[arm] = cfg.skill.text
        elif arm == "placebo":
            ctx[arm] = build_placebo(cfg.skill, cfg.placebo_source)
        elif arm == "old_skill":
            if not cfg.baseline_skill:
                raise ValueError("old_skill arm needs --baseline-skill")
            ctx[arm] = cfg.baseline_skill.text
        else:
            raise ValueError(f"unknown arm {arm!r}; choose from {ARMS + ('old_skill',)}")
    return ctx


_dead: dict[str, str] = {}


def _call(model: Provider, system: str, prompt: str):
    """Call a model unless an earlier call already hit an auth/billing error."""
    if model.spec in _dead:
        raise RuntimeError(f"skipped: {_dead[model.spec]}")
    try:
        return model.complete(system, prompt)
    except FatalProviderError as exc:
        _dead[model.spec] = str(exc)[:160]
        raise


def _one_run(cfg: RunConfig, model: Provider, case: EvalCase, arm: str, ctx: str | None, out: Path) -> dict:
    try:
        comp = _call(model, system_prompt(ctx), case.prompt)
        text, tokens, ms, error = comp.text, comp.total_tokens, comp.duration_ms, None
    except Exception as exc:
        text, tokens, ms, error = "", 0, 0, str(exc)
    _write(out / "outputs" / "response.md", text)
    timing = {"total_tokens": tokens, "duration_ms": ms}
    _write(out / "timing.json", timing)
    grading = grade(case.prompt, text, case.assertions, cfg.judge) if not error else {
        "assertion_results": [], "summary": {"pass_rate": None}, "error": error}
    _write(out / "grading.json", grading)
    return {"model": model.spec, "arm": arm, "eval": case.id, "pass_rate": grading["summary"]["pass_rate"],
            "tokens": tokens, "duration_ms": ms, "error": error}


CATALOG_PROMPT = """A user sent this request:
<request>
{prompt}
</request>

Which ONE skill should be loaded to handle it? If none fits, answer none.
Reply with only the skill name.

Available skills:
{menu}"""


def _one_selection(model: Provider, case: EvalCase, catalog: list[Skill], seed: int, out: Path) -> dict:
    rng = random.Random(seed)
    order = catalog[:]
    rng.shuffle(order)
    menu = "\n".join(f"- {s.name}: {s.description}" for s in order)
    names = {s.name.lower(): s.name for s in catalog}
    try:
        reply = _call(model, "", CATALOG_PROMPT.format(prompt=case.prompt, menu=menu)).text
        error = None
    except Exception as exc:
        reply, error = "", str(exc)
    chosen = "none"
    for tok in re.findall(r"[\w\-.]+", reply.lower()):
        if tok in names:
            chosen = names[tok]
            break
    expected = case.expected_skill or "none"
    rec = {"model": model.spec, "eval": case.id, "seed": seed, "order": [s.name for s in order],
           "reply": reply.strip()[:200], "selected": chosen, "expected": expected,
           "correct": chosen.lower() == str(expected).lower(), "error": error}
    _write(out / "selection.json", rec)
    return rec


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "stddev": None, "n": 0}
    return {"mean": round(statistics.fmean(values), 4),
            "stddev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0, "n": len(values)}


def verdict(arms: dict) -> str:
    w = (arms.get("with_skill") or {}).get("pass_rate", {}).get("mean")
    wo = (arms.get("without_skill") or {}).get("pass_rate", {}).get("mean")
    pl = (arms.get("placebo") or {}).get("pass_rate", {}).get("mean")
    if w is None or wo is None:
        return "insufficient data"
    notes = []
    if w < wo - EPS:
        notes.append("skill HURTS on this model")
    elif w > wo + EPS:
        if pl is None:
            notes.append("skill helps (add a placebo arm to confirm it's the content)")
        elif w > pl + EPS:
            notes.append("skill content helps")
        else:
            notes.append("gain comes from extra context, not the skill's content")
    else:
        notes.append("no measurable effect")
    if pl is not None and pl < wo - EPS:
        notes.append("model is distracted by irrelevant context; check description triggering")
    return "; ".join(notes)


def aggregate(cfg: RunConfig, runs: list[dict], selections: list[dict]) -> dict:
    per_model: dict = {}
    for model in cfg.models:
        arms = {}
        for arm in cfg.arms:
            rs = [r for r in runs if r["model"] == model.spec and r["arm"] == arm]
            ok = [r for r in rs if not r["error"]]
            arms[arm] = {
                "pass_rate": _stats([r["pass_rate"] for r in ok if r["pass_rate"] is not None]),
                "tokens": _stats([r["tokens"] for r in ok]),
                "time_seconds": _stats([r["duration_ms"] / 1000 for r in ok]),
                "errors": len(rs) - len(ok),
            }
        delta = {}
        for other in ("without_skill", "placebo", "old_skill"):
            if "with_skill" in arms and other in arms:
                a, b = arms["with_skill"]["pass_rate"]["mean"], arms[other]["pass_rate"]["mean"]
                ta, tb = arms["with_skill"]["tokens"]["mean"], arms[other]["tokens"]["mean"]
                delta[f"with_skill_vs_{other}"] = {
                    "pass_rate": round(a - b, 4) if a is not None and b is not None else None,
                    "tokens": round(ta - tb, 1) if ta is not None and tb is not None else None,
                }
        entry = {"arms": arms, "delta": delta, "verdict": verdict(arms)}
        sel = [s for s in selections if s["model"] == model.spec and not s["error"]]
        if sel:
            entry["catalog_selection"] = {
                "accuracy": round(sum(s["correct"] for s in sel) / len(sel), 4),
                "n": len(sel),
                "catalog_size": len(cfg.catalog),
            }
        per_model[model.spec] = entry
    return {
        "skill": cfg.skill.name,
        "evals": len(cfg.evals),
        "trials": cfg.trials,
        "arms": list(cfg.arms),
        "judge": cfg.judge.spec if cfg.judge else None,
        "models": per_model,
    }


def run(cfg: RunConfig, workspace: Path, progress: Callable[[str], None] = lambda _: None) -> tuple[Path, dict]:
    _dead.clear()
    iteration = next_iteration(Path(workspace))
    ctx = _contexts(cfg)
    catalog = list(cfg.catalog)
    if catalog and cfg.skill.name not in {s.name for s in catalog}:
        catalog.append(cfg.skill)

    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.jobs)) as pool:
        for case in cfg.evals:
            for model in cfg.models:
                base = iteration / f"eval-{slug(case.id)}" / slug(model.spec)
                for arm in cfg.arms:
                    for t in range(1, cfg.trials + 1):
                        tasks.append(pool.submit(_one_run, cfg, model, case, arm, ctx[arm], base / arm / f"trial-{t}"))
                if catalog:
                    for t in range(1, cfg.trials + 1):
                        tasks.append(pool.submit(_one_selection, model, case, catalog, cfg.seed + t,
                                                 base / "catalog" / f"trial-{t}"))
        runs, selections = [], []
        for i, fut in enumerate(as_completed(tasks), 1):
            rec = fut.result()
            (selections if "selected" in rec else runs).append(rec)
            progress(f"[{i}/{len(tasks)}] {rec['model']} eval {rec['eval']} {rec.get('arm', 'catalog')}"
                     + (f" ERROR {rec['error'][:80]}" if rec.get("error") else ""))

    bench = aggregate(cfg, runs, selections)
    _write(iteration / "benchmark.json", bench)
    _write(iteration / "runs.json", {"runs": runs, "selections": selections})
    return iteration, bench
