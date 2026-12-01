"""Render benchmark.json as Markdown (for PR comments / job summaries) and HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path


def _pct(v) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def _signed(v) -> str:
    return "–" if v is None else f"{v * 100:+.0f} pts"


def to_markdown(bench: dict) -> str:
    arms = bench["arms"]
    lines = [
        f"## skilleval: `{bench['skill']}`",
        "",
        f"{bench['evals']} evals × {bench['trials']} trial(s) · arms: {', '.join(arms)}"
        + (f" · judge: `{bench['judge']}`" if bench.get("judge") else ""),
        "",
        "| Model | " + " | ".join(arms) + " | Δ vs no skill | Δ vs placebo | Catalog pick | Verdict |",
        "|---|" + "---|" * len(arms) + "---|---|---|---|",
    ]
    for model, m in bench["models"].items():
        cells = [_pct(m["arms"][a]["pass_rate"]["mean"]) for a in arms]
        d = m["delta"]
        cat = m.get("catalog_selection")
        lines.append(
            f"| `{model}` | " + " | ".join(cells)
            + f" | {_signed((d.get('with_skill_vs_without_skill') or {}).get('pass_rate'))}"
            + f" | {_signed((d.get('with_skill_vs_placebo') or {}).get('pass_rate'))}"
            + f" | {_pct(cat['accuracy']) if cat else '–'}"
            + f" | {m['verdict']} |"
        )
    errs = sum(arm["errors"] for m in bench["models"].values() for arm in m["arms"].values())
    if errs:
        lines += ["", f"> ⚠️ {errs} model call(s) failed and were excluded. See `runs.json` for details."]
    lines += ["", "<details><summary>Token cost (mean per run)</summary>", "",
              "| Model | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for model, m in bench["models"].items():
        lines.append(f"| `{model}` | " + " | ".join(
            "–" if m["arms"][a]["tokens"]["mean"] is None else f"{m['arms'][a]['tokens']['mean']:.0f}" for a in arms) + " |")
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def to_html(bench: dict) -> str:
    arms = bench["arms"]
    rows = []
    for model, m in bench["models"].items():
        cells = []
        for a in arms:
            v = m["arms"][a]["pass_rate"]["mean"]
            width = 0 if v is None else int(v * 100)
            cells.append(f'<td><div class="bar"><span style="width:{width}%"></span></div>{_pct(v)}</td>')
        d = m["delta"]
        dv = (d.get("with_skill_vs_without_skill") or {}).get("pass_rate")
        cls = "pos" if dv and dv > 0 else "neg" if dv and dv < 0 else ""
        cat = m.get("catalog_selection")
        rows.append(
            f"<tr><td><code>{html.escape(model)}</code></td>{''.join(cells)}"
            f'<td class="{cls}">{_signed(dv)}</td>'
            f"<td>{_signed((d.get('with_skill_vs_placebo') or {}).get('pass_rate'))}</td>"
            f"<td>{_pct(cat['accuracy']) if cat else '–'}</td>"
            f"<td>{html.escape(m['verdict'])}</td></tr>"
        )
    head = "".join(f"<th>{html.escape(a)}</th>" for a in arms)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>skilleval · {html.escape(bench['skill'])}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1f2328}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #d0d7de;padding:.5rem;text-align:left;vertical-align:middle}}
.bar{{background:#eaeef2;border-radius:4px;height:8px;width:90px;margin-bottom:2px}}.bar span{{display:block;height:8px;border-radius:4px;background:#2da44e}}
.pos{{color:#1a7f37;font-weight:600}}.neg{{color:#cf222e;font-weight:600}}code{{font-size:13px}}
@media (prefers-color-scheme:dark){{body{{background:#0d1117;color:#e6edf3}}th,td{{border-color:#30363d}}.bar{{background:#30363d}}}}
</style></head><body>
<h1>skilleval: <code>{html.escape(bench['skill'])}</code></h1>
<p>{bench['evals']} evals × {bench['trials']} trial(s){' · judge: <code>' + html.escape(bench['judge']) + '</code>' if bench.get('judge') else ''}</p>
<table><thead><tr><th>Model</th>{head}<th>Δ vs no skill</th><th>Δ vs placebo</th><th>Catalog pick</th><th>Verdict</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p><small>Placebo = unrelated text of the same length as the skill. If with_skill ≈ placebo, the gain is from extra context, not the skill's content.</small></p>
</body></html>"""


def write_reports(iteration: Path, bench: dict | None = None) -> tuple[Path, Path]:
    iteration = Path(iteration)
    bench = bench or json.loads((iteration / "benchmark.json").read_text(encoding="utf-8"))
    md, page = iteration / "report.md", iteration / "report.html"
    md.write_text(to_markdown(bench), encoding="utf-8")
    page.write_text(to_html(bench), encoding="utf-8")
    return md, page
