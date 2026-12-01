"""Command-line interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .providers import get_provider
from .report import to_markdown, write_reports
from .runner import ARMS, RunConfig, run
from .skill import SkillError, load_catalog, load_evals, load_skill


def _split(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def cmd_run(a: argparse.Namespace) -> int:
    skill = load_skill(a.skill)
    evals = load_evals(skill, a.evals)
    models = [get_provider(m, a.temperature, a.max_tokens, a.timeout) for m in _split(a.models)]
    judge = get_provider(a.judge, 0.0, 2048, a.timeout) if a.judge else None
    cfg = RunConfig(
        skill=skill,
        evals=evals,
        models=models,
        judge=judge,
        arms=tuple(_split(a.arms)),
        trials=a.trials,
        placebo_source=a.placebo,
        baseline_skill=load_skill(a.baseline_skill) if a.baseline_skill else None,
        catalog=load_catalog(a.catalog) if a.catalog else [],
        seed=a.seed,
        jobs=a.jobs,
    )
    workspace = Path(a.workspace or f"{skill.path.resolve()}-workspace")
    log = (lambda m: print(m, file=sys.stderr)) if not a.quiet else (lambda m: None)
    iteration, bench = run(cfg, workspace, log)
    md, page = write_reports(iteration, bench)
    summary = to_markdown(bench)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(summary + "\n")
    print(f"\nWorkspace: {iteration}\nReports:   {md}\n           {page}", file=sys.stderr)

    runs = [arm for m in bench["models"].values() for arm in m["arms"].values()]
    errors = sum(arm["errors"] for arm in runs)
    graded = sum(arm["pass_rate"]["n"] for arm in runs)
    if errors:
        print(f"WARNING: {errors} model call(s) failed; see runs.json in {iteration}", file=sys.stderr)
    if graded == 0:
        print("FAIL: no run produced a graded result (all model calls failed or no assertions were graded)",
              file=sys.stderr)
        return 1

    if a.fail_under is not None:
        bad = [m for m, e in bench["models"].items()
               if (e["delta"].get("with_skill_vs_without_skill") or {}).get("pass_rate") is not None
               and e["delta"]["with_skill_vs_without_skill"]["pass_rate"] < a.fail_under]
        if bad:
            print(f"FAIL: uplift below {a.fail_under:+.2f} for {', '.join(bad)}", file=sys.stderr)
            return 1
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    md, page = write_reports(Path(a.iteration))
    print(md.read_text(encoding="utf-8"))
    print(f"\n{md}\n{page}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="skilleval", description="Measure whether an Agent Skill actually helps.")
    p.add_argument("--version", action="version", version=f"skilleval {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run evals for a skill")
    r.add_argument("skill", help="skill directory containing SKILL.md")
    r.add_argument("-m", "--models", required=True,
                   help="comma-separated model specs, e.g. hf:meta-llama/Llama-3.1-8B-Instruct,mock:lexical")
    r.add_argument("--evals", help="evals.json (default: <skill>/evals/evals.json)")
    r.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated arms (default {','.join(ARMS)}; also old_skill)")
    r.add_argument("--trials", type=int, default=1, help="runs per eval/model/arm (default 1)")
    r.add_argument("--judge", help="model spec used to grade plain-text assertions")
    r.add_argument("--placebo", help="file or skill dir for placebo text (default: bundled unrelated skill)")
    r.add_argument("--baseline-skill", help="previous skill version for the old_skill arm")
    r.add_argument("--catalog", help="directory of skills for the catalog selection test")
    r.add_argument("--workspace", help="output dir (default: <skill>-workspace)")
    r.add_argument("--seed", type=int, default=0, help="seed for catalog shuffling")
    r.add_argument("--jobs", type=int, default=4, help="parallel requests (default 4)")
    r.add_argument("--temperature", type=float, default=None)
    r.add_argument("--max-tokens", type=int, default=1024)
    r.add_argument("--timeout", type=float, default=180, help="seconds per model call (default 180)")
    r.add_argument("--fail-under", type=float, default=None,
                   help="exit 1 if with_skill - without_skill pass rate is below this for any model (e.g. 0.0)")
    r.add_argument("-q", "--quiet", action="store_true")
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("report", help="re-render reports from an iteration directory")
    rp.add_argument("iteration")
    rp.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SkillError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
