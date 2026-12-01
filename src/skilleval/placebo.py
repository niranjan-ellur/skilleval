"""Placebo arm: unrelated context of the same length as the skill.

If with_skill beats without_skill but placebo scores about the same as with_skill,
the gain came from "more context", not from what the skill says.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from .skill import Skill, load_skill


def default_placebo_text() -> str:
    return resources.files("skilleval").joinpath("placebo/sourdough.md").read_text(encoding="utf-8")


def build_placebo(skill: Skill, source: str | Path | None = None) -> str:
    """Return unrelated text trimmed or repeated to match the skill's character length."""
    if source:
        p = Path(source)
        text = load_skill(p).text if (p.is_dir() or p.name == "SKILL.md") else p.read_text(encoding="utf-8")
    else:
        text = default_placebo_text()
    target = len(skill.text)
    if not text.strip():
        raise ValueError("placebo source is empty")
    out = text
    while len(out) < target:
        out += "\n\n" + text
    out = out[:target]
    # avoid cutting mid-word
    cut = out.rfind(" ")
    return out[:cut] if cut > target * 0.9 else out
