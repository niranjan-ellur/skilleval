"""Load Agent Skills (SKILL.md) and their eval sets (evals/evals.json)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


class SkillError(ValueError):
    pass


@dataclass
class Skill:
    path: Path
    name: str
    description: str
    body: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """The SKILL.md content as an agent would see it once the skill activates."""
        return f"# Skill: {self.name}\n\n{self.description}\n\n{self.body}".strip()


@dataclass
class EvalCase:
    id: str
    prompt: str
    expected_output: str = ""
    assertions: list[Any] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    expected_skill: str | None = None


def parse_skill_md(text: str, path: Path | None = None) -> Skill:
    m = _FRONTMATTER.match(text.lstrip("﻿"))
    if not m:
        raise SkillError(f"{path or 'SKILL.md'}: missing YAML frontmatter")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise SkillError(f"{path or 'SKILL.md'}: invalid frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise SkillError(f"{path or 'SKILL.md'}: frontmatter must be a mapping")
    name, desc = meta.get("name"), meta.get("description")
    if not name or not desc:
        raise SkillError(f"{path or 'SKILL.md'}: frontmatter needs 'name' and 'description'")
    return Skill(
        path=path or Path("."),
        name=str(name),
        description=str(desc).strip(),
        body=text[m.end():].strip(),
        metadata=meta,
    )


def load_skill(skill_dir: str | Path) -> Skill:
    skill_dir = Path(skill_dir)
    md = skill_dir / "SKILL.md" if skill_dir.is_dir() else skill_dir
    if not md.is_file():
        raise SkillError(f"SKILL.md not found at {md}")
    return parse_skill_md(md.read_text(encoding="utf-8"), md.parent)


def load_evals(skill: Skill, evals_path: str | Path | None = None) -> list[EvalCase]:
    path = Path(evals_path) if evals_path else skill.path / "evals" / "evals.json"
    if not path.is_file():
        raise SkillError(f"evals file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for i, raw in enumerate(data.get("evals", []), start=1):
        if "prompt" not in raw:
            raise SkillError(f"{path}: eval #{i} has no 'prompt'")
        cases.append(
            EvalCase(
                id=str(raw.get("id", i)),
                prompt=raw["prompt"],
                expected_output=raw.get("expected_output", ""),
                assertions=list(raw.get("assertions", [])),
                files=list(raw.get("files", [])),
                expected_skill=raw.get("expected_skill", data.get("skill_name", skill.name)),
            )
        )
    if not cases:
        raise SkillError(f"{path}: no evals defined")
    return cases


def load_catalog(catalog_dir: str | Path) -> list[Skill]:
    """Every subdirectory containing a SKILL.md becomes a catalog entry."""
    root = Path(catalog_dir)
    skills = [load_skill(p.parent) for p in sorted(root.glob("*/SKILL.md"))]
    if not skills:
        raise SkillError(f"no skills found under {root}")
    return skills


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "x"
