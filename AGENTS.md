# AGENTS.md

Instructions for coding agents working **on** PyTranscribe. (Agents that *use* the tool to
transcribe recordings follow the skill in `src/pytranscribe/skill/SKILL.md` instead.)

## What this is

A local, agent-first CLI (`pytranscribe`) that transcribes Swedish and English recordings into
Markdown, with KB-Whisper (Swedish) and Whisper large-v3-turbo (English) via faster-whisper.
Design: `SPEC.md`. Architecture and how to extend: `docs/developer-guide.md`.

## Commands

```bash
uv sync --all-extras            # install dependencies into .venv
uv run pytest                   # unit tests, ~15 s, no models needed; keep them green
uv run pytest -m slow           # integration tests with real models (minutes)
uv run ruff check src tests     # lint (must pass)
uv run ruff format src tests    # format
uv run mypy                     # type check (must pass)
uv run pytranscribe doctor      # environment check
```

## Layout

- `src/pytranscribe/cli/`: entry point, receipts, one module per command in `commands/`.
- `src/pytranscribe/jobs/`: job folders, GPU queue, foreground/background runner.
- `src/pytranscribe/pipeline.py`: the per-recording steps; heavy parts via `PipelineServices`.
- `src/pytranscribe/{media,vad,language,units,quality,paragraphs,glossary,fingerprint}.py`: components.
- `src/pytranscribe/engine/`, `speakers/`, `writers/`: models, speaker labels, output formats.
- `src/pytranscribe/skill/`: the Agent Skill shipped to agents (`pytranscribe install-skill`).
- `tests/unit/` (fakes in `tests/fakes.py`), `tests/integration/` (real models, `-m slow`).
- `scripts/benchmark.py`: speed/memory benchmark; results in `docs/benchmarks.md`.

## Rules

- stdout is reserved for the single JSON receipt (`cli/receipts.emit`). Never `print()` elsewhere;
  use `logging` (stderr) or the progress reporter.
- Errors are `UsageError` / `EnvironmentProblem` / `InputProblem` with a stable snake_case
  `code` and a one-line `hint`. New codes go into `skill/reference/troubleshooting.md`.
- The Markdown output is a versioned contract (`pytranscribe-md/1`, see `writers/markdown.py` and
  `tests/unit/test_writers.py`). Do not change its structure without bumping `MARKDOWN_FORMAT`
  and updating SPEC.md 5.2 and `skill/reference/output-format.md`.
- No network access while transcribing: models load from the local cache only, and only
  `pytranscribe models download` may download (see `src/pytranscribe/offline.py`). Never add
  downloads, update checks or telemetry to the transcription path.
- Import `faster_whisper`, `ctranslate2`, `torch`, `pyannote` lazily (inside functions).
- Keep at most one model loaded (`EngineManager`); the GPU has 4 GB.
- Put tunable numbers in `config.py` (with a comment on their source), not inline.
- Every bug fix gets a unit test that fails without the fix. Use the fakes; real models only in
  `tests/integration/`.
- Match the existing style: type hints everywhere, docstrings that explain purpose, comments that
  explain *why*.
- When behaviour visible to agents changes, update `src/pytranscribe/skill/SKILL.md` too.
