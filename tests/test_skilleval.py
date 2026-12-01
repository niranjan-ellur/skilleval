import json
from pathlib import Path

import pytest

from skilleval.cli import main
from skilleval.grading import grade, grade_code
from skilleval.placebo import build_placebo
from skilleval.providers import Completion, MockLexical, Provider, get_provider
from skilleval.runner import RunConfig, run, verdict
from skilleval.skill import SkillError, load_catalog, load_evals, load_skill, parse_skill_md

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "examples" / "skills" / "acme-deploy"
CATALOG = ROOT / "examples" / "catalog"


def test_parse_skill_md_quoted_description_with_dashes():
    s = parse_skill_md('---\nname: x\ndescription: "a --- b"\n---\nbody\n')
    assert s.description == "a --- b" and s.body == "body"


def test_parse_skill_md_rejects_missing_fields():
    with pytest.raises(SkillError):
        parse_skill_md("---\nname: x\n---\nbody")
    with pytest.raises(SkillError):
        parse_skill_md("no frontmatter")


def test_non_ascii_skill(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nname: café\ndescription: crème brûlée\n---\nñ", encoding="utf-8")
    assert load_skill(tmp_path).name == "café"


def test_load_example_skill_and_evals():
    skill = load_skill(SKILL)
    evals = load_evals(skill)
    assert skill.name == "acme-deploy"
    assert len(evals) == 5 and all(e.expected_skill == "acme-deploy" for e in evals)


def test_placebo_matches_length_and_is_unrelated():
    skill = load_skill(SKILL)
    p = build_placebo(skill)
    assert abs(len(p) - len(skill.text)) <= len(skill.text) * 0.1
    assert "8443" not in p


@pytest.mark.parametrize("a,out,ok", [
    ({"type": "contains", "value": "8443"}, "use port 8443", True),
    ({"type": "not_contains", "value": "port 80"}, "use port 8443", True),
    ({"type": "regex", "value": r"release/\d{4}\.\d{2}"}, "release/2026.12", True),
    ({"type": "exact", "value": "12"}, " 12\n", True),
    ({"type": "contains_all", "value": ["a", "zz"]}, "abc", False),
    ({"type": "contains_any", "value": ["x", "b"]}, "abc", True),
])
def test_code_assertions(a, out, ok):
    assert grade_code(a, out)[0] is ok


def test_unknown_assertion_type():
    with pytest.raises(ValueError):
        grade_code({"type": "nope", "value": 1}, "x")


class FakeJudge(Provider):
    spec = "fake:judge"

    def complete(self, system, prompt):
        return Completion('Sure: [{"passed": true, "evidence": "ok"}, {"passed": false, "evidence": "no"}]', 10, 1)


def test_llm_judge_parsing_and_ungraded():
    g = grade("t", "out", ["a", "b", {"type": "contains", "value": "out"}], FakeJudge())
    assert [r["passed"] for r in g["assertion_results"]] == [True, False, True]
    assert g["summary"]["pass_rate"] == pytest.approx(2 / 3, abs=1e-3)
    g2 = grade("t", "out", ["a"], None)
    assert g2["summary"]["ungraded"] == 1 and g2["summary"]["pass_rate"] is None


def test_provider_specs(monkeypatch):
    assert isinstance(get_provider("mock:lexical"), MockLexical)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError):
        get_provider("hf:meta-llama/Llama-3.1-8B-Instruct")
    with pytest.raises(ValueError):
        get_provider("github:openai/gpt-4.1-mini")
    with pytest.raises(ValueError):
        get_provider("nonsense")


def test_verdict_rules():
    arm = lambda v: {"pass_rate": {"mean": v}}
    assert verdict({"with_skill": arm(0.8), "without_skill": arm(0.2), "placebo": arm(0.2)}) == "skill content helps"
    assert "extra context" in verdict({"with_skill": arm(0.8), "without_skill": arm(0.2), "placebo": arm(0.8)})
    assert "HURTS" in verdict({"with_skill": arm(0.1), "without_skill": arm(0.5), "placebo": arm(0.5)})
    assert "distracted" in verdict({"with_skill": arm(0.5), "without_skill": arm(0.5), "placebo": arm(0.1)})


def test_end_to_end_mock(tmp_path):
    skill = load_skill(SKILL)
    cfg = RunConfig(skill=skill, evals=load_evals(skill), models=[MockLexical()], judge=MockLexical(),
                    trials=2, catalog=load_catalog(CATALOG), jobs=2)
    iteration, bench = run(cfg, tmp_path)
    m = bench["models"]["mock:lexical"]
    assert m["arms"]["with_skill"]["pass_rate"]["mean"] > m["arms"]["without_skill"]["pass_rate"]["mean"]
    assert m["delta"]["with_skill_vs_placebo"]["pass_rate"] > 0
    assert m["catalog_selection"]["accuracy"] == 1.0
    assert (iteration / "eval-port" / "mock-lexical" / "with_skill" / "trial-1" / "grading.json").is_file()
    assert json.loads((iteration / "benchmark.json").read_text())["skill"] == "acme-deploy"
    # second run gets a new iteration
    it2, _ = run(cfg, tmp_path)
    assert it2.name == "iteration-2"


def test_cli_fail_under(tmp_path, capsys):
    rc = main(["run", str(SKILL), "-m", "mock:lexical", "--workspace", str(tmp_path), "-q", "--fail-under", "0.9"])
    assert rc == 1
    rc = main(["run", str(SKILL), "-m", "mock:lexical", "--workspace", str(tmp_path), "-q", "--fail-under", "0.0"])
    assert rc == 0
    assert "acme-deploy" in capsys.readouterr().out
    assert (tmp_path / "iteration-2" / "report.html").is_file()


class Broken(Provider):
    spec = "broken:x"

    def complete(self, system, prompt):
        raise RuntimeError("boom")


def test_all_calls_failing_exits_nonzero(tmp_path, monkeypatch):
    import skilleval.cli as cli
    monkeypatch.setattr(cli, "get_provider", lambda *a, **k: Broken())
    rc = main(["run", str(SKILL), "-m", "broken:x", "--workspace", str(tmp_path), "-q"])
    assert rc == 1
    assert "failed" in (tmp_path / "iteration-1" / "report.md").read_text()


def test_billing_error_stops_further_calls(tmp_path):
    from skilleval.providers import FatalProviderError

    class NoCredits(Provider):
        spec = "nocredits:x"
        calls = 0

        def complete(self, system, prompt):
            NoCredits.calls += 1
            raise FatalProviderError("HTTP 402: Purchase pre-paid credits")

    skill = load_skill(SKILL)
    cfg = RunConfig(skill=skill, evals=load_evals(skill), models=[NoCredits()], trials=2, jobs=1)
    run(cfg, tmp_path)
    assert NoCredits.calls == 1


def test_backup_key_fallback(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from skilleval.providers import OpenAICompatible

    seen = []

    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        key = req.headers["Authorization"].split()[-1]
        seen.append(key)
        if key == "primary":
            raise urllib.error.HTTPError(req.full_url, 429, "quota", {"Retry-After": "0"}, io.BytesIO(b"quota"))
        return Resp(b'{"choices":[{"message":{"content":"ok"}}],"usage":{"total_tokens":3}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    p = OpenAICompatible("gemini:x", "https://example.test", "x", ["primary", "backup"], retries=1)
    assert p.complete("", "hi").text == "ok"
    assert p.complete("", "again").text == "ok"
    assert seen == ["primary", "primary", "backup", "backup"]


def test_backup_env_var(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    monkeypatch.setenv("GEMINI_API_KEY_BACKUP", "b")
    assert get_provider("gemini:x").api_keys == ["a", "b"]
