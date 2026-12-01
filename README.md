# skilleval

**Does your Agent Skill actually help, or is it just more tokens?**

`skilleval` runs the evals in a skill's `evals/evals.json` across several models and three arms, then tells you, per model, whether the *content* of your `SKILL.md` is what moves the needle.

| Arm | What the model sees |
|---|---|
| `without_skill` | just the task |
| `with_skill` | the task + your `SKILL.md` |
| `placebo` | the task + unrelated text of the **same length** |
| `old_skill` *(optional)* | the task + a previous version of the skill |

It follows the eval workflow in the [Agent Skills guide](https://agentskills.io) (same `evals.json`, `iteration-N/` workspace, `grading.json`, `timing.json`, `benchmark.json`).

## Quick start

```bash
pip install -e .

# Offline demo, no keys needed
skilleval run examples/skills/acme-deploy -m mock:lexical --judge mock:lexical \
  --catalog examples/catalog --trials 2

# Real models via Hugging Face Inference Providers
export HF_TOKEN=hf_...   # fine-grained token with "Make calls to Inference Providers"
skilleval run examples/skills/acme-deploy \
  -m hf:meta-llama/Llama-3.1-8B-Instruct,hf:openai/gpt-oss-20b \
  --judge hf:meta-llama/Llama-3.3-70B-Instruct --catalog examples/catalog --trials 3
```

Real run on Gemini (5 evals × 3 trials per arm, judge `gemini-3.1-flash-lite`, Dec 2026):

| Model | without_skill | with_skill | placebo | Δ vs no skill | Δ vs placebo | Catalog pick | Verdict |
|---|---|---|---|---|---|---|---|
| `gemini:gemini-3.5-flash-lite` | 17% | 100% | 0% | +83 pts | +100 pts | 100% | skill content helps; model is distracted by irrelevant context |
| `gemini:gemini-3.1-flash-lite` | 20% | 100% | 0% | +80 pts | +100 pts | 100% | skill content helps; model is distracted by irrelevant context |

Mean tokens per run:

| Model | without_skill | with_skill | placebo |
|---|---|---|---|
| `gemini:gemini-3.5-flash-lite` | 229 | 390 | 392 |
| `gemini:gemini-3.1-flash-lite` | 508 | 389 | 427 |

On `gemini-3.1-flash-lite` the skill made runs cheaper as well as correct: the model stopped hedging and answered with the convention. On `gemini-3.5-flash-lite` the no-skill answers were short but wrong, so the skill's extra context costs about 160 tokens per run for a +83 point gain.

Output of the offline demo:

| Model | without_skill | with_skill | placebo | Δ vs no skill | Δ vs placebo | Catalog pick | Verdict |
|---|---|---|---|---|---|---|---|
| `mock:lexical` | 0% | 40% | 0% | +40 pts | +40 pts | 100% | skill content helps |

Each run also writes `report.md` (paste it into a PR) and `report.html`.

## Reading the verdict

| Pattern | Meaning |
|---|---|
| with_skill > placebo ≈ without_skill | **Skill content helps** |
| with_skill ≈ placebo > without_skill | The gain comes from extra context, not your instructions |
| placebo < without_skill | The model is distracted by irrelevant context, so tighten your description so the skill only triggers when relevant |
| with_skill < without_skill | **The skill hurts on this model**. Treat it as a finding, not noise |

## Models

| Spec | Backend |
|---|---|
| `hf:meta-llama/Llama-3.1-8B-Instruct` | [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) (`HF_TOKEN`); suffixes like `:fastest` work |
| `gemini:<model>` | Google Gemini API, OpenAI-compatible endpoint (`GEMINI_API_KEY`) |
| `openai:gpt-4.1-mini` | OpenAI (`OPENAI_API_KEY`) |
| `ollama:llama3.1` | Local Ollama |
| `compat:my-model@https://host/v1` | Any OpenAI-compatible server (`SKILLEVAL_API_KEY`) |
| `mock:lexical` | Deterministic offline model for tests and demos |

Every key variable also accepts a fallback named `<NAME>_BACKUP` (for example `GEMINI_API_KEY_BACKUP`). When the primary key hits an auth, billing or quota error, skilleval switches to the backup and finishes the run.

## Assertions

Plain strings (as in the Agent Skills guide) are graded by the `--judge` model. Objects are graded by code:

```json
{"type": "contains", "value": "8443", "text": "Names port 8443"}
{"type": "regex", "value": "release/\\d{4}\\.\\d{2}"}
{"type": "exact", "value": "12"}
{"type": "not_contains", "value": "port 80"}
{"type": "contains_all", "value": ["helm rollback", "#acme-incidents"]}
```

## In CI

`.github/workflows/skill-eval.yml` runs the evals on Gemini or Hugging Face models whenever a skill changes, writes the table to the job summary, and fails if the skill makes any model worse (`--fail-under 0.0`) or if every model call fails. Add a repository secret `SKILLEVAL_API_KEY_GEMINI` (a Gemini API key) or `HF_TOKEN`. An optional `SKILLEVAL_API_KEY_GEMINI_BACKUP` takes over automatically when the first key runs out of quota; the workflow uses whichever is set and prints the models your key can reach.

## CLI

```
skilleval run SKILL_DIR -m MODELS [--judge MODEL] [--arms without_skill,with_skill,placebo,old_skill]
              [--trials N] [--catalog DIR] [--placebo FILE] [--baseline-skill DIR]
              [--workspace DIR] [--jobs N] [--fail-under DELTA]
skilleval report WORKSPACE/iteration-N
```

## Scope

skilleval measures the effect of skill *content in context*. It loads `SKILL.md` into the system prompt, so it does not exercise tool use, scripts, or file outputs inside a full agent loop. Use it for fast, cheap, repeatable signals, and pair it with agent-level runs for file-producing skills.

## License

MIT
