# PyTranscribe developer guide

This guide is for people and coding agents who change PyTranscribe. It explains how the code is
organised, which rules keep it reliable, and how to extend it. For what the tool does and why,
read [SPEC.md](../SPEC.md); for using it, the [README](../README.md) and the agent skill in
[src/pytranscribe/skill/SKILL.md](../src/pytranscribe/skill/SKILL.md).

## Contents

1. [Setting up](#1-setting-up)
2. [Architecture](#2-architecture)
3. [Module map](#3-module-map)
4. [The life of a recording](#4-the-life-of-a-recording)
5. [Rules that keep it reliable](#5-rules-that-keep-it-reliable)
6. [Extending PyTranscribe](#6-extending-pytranscribe)
7. [Testing](#7-testing)
8. [Benchmarks and tuning](#8-benchmarks-and-tuning)
9. [Windows notes](#9-windows-notes)
10. [Releasing a new version](#10-releasing-a-new-version)

## 1. Setting up

Requirements: Python 3.12+ (3.13 is used), [uv](https://docs.astral.sh/uv/), ffmpeg on PATH,
optionally an NVIDIA GPU with a recent driver.

```bash
uv sync --all-extras          # creates .venv with all dependencies, including the speakers extra
uv run pytranscribe doctor    # checks ffmpeg, GPU, CUDA libraries, models
uv run pytest                 # unit tests (about 15 s, no models needed)
uv run pytest -m slow         # integration tests with real models (minutes; needs downloads)
uv run ruff check src tests   # lint
uv run ruff format src tests  # format
uv run mypy                   # type check (configured in pyproject.toml)
```

`uv run pytranscribe ...` runs the CLI from the working copy. The globally installed command
(`uv tool install --editable ".[speakers]"`) also points at this folder, so code changes take
effect immediately for agents too. Only dependency changes need a reinstall
(`uv tool install --editable ".[speakers]" --force`).

## 2. Architecture

```text
            ┌──────────────────────── cli/ ────────────────────────┐
 agent ───► │ main.py: parse args → command.run() → JSON receipt   │
            │ commands/: transcribe, status, probe, doctor, ...    │
            └───────────┬─────────────────────────────┬────────────┘
                        │ create / run / wait          │ inspect
                        ▼                              ▼
            ┌─────────── jobs/ ───────────┐   doctor.py, model_store.py,
            │ store: job folders, status  │   skill.py, estimate.py
            │ queue: one job on the GPU   │
            │ runner: run_job, background │
            └───────────┬─────────────────┘
                        │ for each recording
                        ▼
            ┌──────────────── pipeline.py ────────────────┐
            │ probe → skip? → extract → VAD → language →  │
            │ model choice → work units (checkpointed) →  │
            │ speakers → quality → paragraphs → write     │
            └─┬──────┬──────┬───────┬────────┬───────┬────┘
              │      │      │       │        │       │
           media   vad  language  engine/  speakers/ writers/
          (ffmpeg)            (models)  (pyannote) (md, json)
```

Three layers, each depending only on the ones below:

1. **CLI** (`cli/`): argument parsing, receipts, exit codes. No transcription logic.
2. **Jobs** (`jobs/`): job records, the GPU queue, background workers. Knows nothing about
   models; it calls the pipeline per recording.
3. **Pipeline and components**: the actual work. Heavy components (models, VAD, ffmpeg,
   diarization) are reached through `PipelineServices`, so they can be replaced with fakes.

Pure logic (no I/O, no models) lives in small modules that are easy to test: `units`,
`language` (window choice, averaging), `quality`, `paragraphs`, `model_catalog`,
`speakers/assign`, `fingerprint`, `glossary`, `writers/*`, `util/yamlfmt`.

## 3. Module map

| Module | Responsibility |
|---|---|
| `cli/main.py` | Entry point `pytranscribe`; builds the parser from `cli/commands/`, turns every error into a receipt. |
| `cli/receipts.py` | The JSON documents on stdout; maps job states to exit codes. |
| `cli/parser.py` | argparse subclass whose errors raise `UsageError` (exit 2, JSON). |
| `cli/commands/*.py` | One module per command: help texts, options, `run()`. |
| `jobs/store.py` | Job folders (`job.json`, `status.json`, `worker.json`, `log.txt`), liveness checks, pruning. |
| `jobs/queue.py` | First-come-first-served GPU lock (`runner.lock`). |
| `jobs/runner.py` | `run_job` (foreground and worker), `start_background`, `wait_for_job`, heartbeat thread. |
| `pipeline.py` | The steps for one recording; GPU fallbacks; `FileResult`; `PipelineServices`. |
| `media.py` | ffprobe parsing, choosing the audio stream, extracting it as lossless FLAC (16 kHz mono), loading it as float32. |
| `vad.py` | Speech regions with Silero VAD (via faster-whisper). |
| `language.py` | Window selection, sv/en restriction and averaging, `detect_language`. |
| `units.py` | Cutting a recording into ~10-minute work units at pauses. |
| `model_catalog.py` | Model definitions (`CATALOG`), automatic choice, out-of-memory fallbacks. |
| `engine/base.py` | The `Engine` protocol, `DecodeOptions`, GPU error types. |
| `engine/faster_whisper_engine.py` | The production engine (faster-whisper/CTranslate2). |
| `engine/__init__.py` | `EngineManager`: keeps at most one model loaded. |
| `gpu.py` | CUDA DLL paths on Windows, NVML free-memory queries, CUDA library checks. |
| `speakers/assign.py` | Pure logic: words to speaker turns, splitting segments, `Speaker N` labels. |
| `speakers/pyannote_backend.py` | pyannote diarization (optional extra). |
| `quality.py` | Boilerplate removal and quality flags. |
| `paragraphs.py` | Grouping segments into Markdown paragraphs. |
| `glossary.py` | Glossary sources, parsing, fitting into the prompt budget. |
| `fingerprint.py` | Source/request fingerprints, up-to-date and edited checks. |
| `workdir.py` | Resumable work folders and the unit checkpoint. |
| `writers/markdown.py` | The Markdown format contract (`pytranscribe-md/1`). |
| `writers/json_writer.py` | The JSON companion (`pytranscribe.transcript/1`). |
| `progress.py` | Progress lines, percentages weighted by duration, ETA. |
| `estimate.py` | Processing-speed history and estimates. |
| `doctor.py` | Environment checks. |
| `model_store.py` | Model download, local conversion of opt-in models, removal, cache status. |
| `skill.py` + `skill/` | The packaged Agent Skill and its installer. |
| `transcript.py` | Data model: `Segment`, `Word`, `Paragraph`, `Transcript`, ... |
| `request.py` | `TranscribeRequest`: validated options of one `transcribe` command. |
| `offline.py` | Offline guarantee: Hugging Face offline mode and telemetry opt-outs, applied by the CLI. |
| `config.py` | Tunable constants and defaults, with their sources. |
| `errors.py` | Error classes with codes and hints; `ExitCode`. |
| `paths.py` | App folders, transcript names, input discovery. |
| `util/` | Atomic writes, YAML scalars, time formatting, file lock, process helpers. |

## 4. The life of a recording

`pytranscribe transcribe lecture.mp4`:

1. `cli/commands/transcribe.py` validates options into a `TranscribeRequest`, expands the
   paths (`paths.discover_inputs`), creates a job (`JobStore.create`) and either runs it
   (`run_job`) or starts a background worker (`start_background`) and waits (`wait_for_job`).
2. `run_job` waits for the GPU lock (`GpuQueue`), probes durations for progress weighting and
   calls `Pipeline.process` per recording, updating `status.json` as it goes.
3. `Pipeline.process` (one `_RecordingRun`):
   1. `media.probe` + `choose_audio_stream`; `load_glossary`; fingerprints.
   2. `inspect_existing`: up to date → `skipped`; edited Markdown → `transcript_edited` error.
   3. `WorkDir` (keyed by fingerprints): extracted audio (`audio.flac`), `speech.json`, `language.json`,
      `plan.json`, `checkpoint.jsonl`, `hotwords.json`, `speakers.json`. Every step first looks
      for its cached result, which is how an interrupted run resumes.
   4. `detect_speech` → `detect_language` (Whisper turbo) → `choose_model`.
   5. Per work unit: `engine.transcribe` with hotwords, then append to the checkpoint. GPU
      out of memory or failure → `_with_fallback` picks a smaller model or the CPU and retries
      the unit.
   6. Optional speakers: `diarizer.diarize` → `assign_speakers`.
   7. `quality.remove_boilerplate` → renumber → `quality.flag_segments` →
      `build_paragraphs` → `Transcript`.
   8. `write_transcript`: JSON first, then Markdown (both atomic); delete the work folder;
      record the speed for future estimates.
4. The receipt (`job_outcome`) lists per-recording results and decides the exit code.

## 5. Rules that keep it reliable

- **stdout belongs to the receipt.** Only `cli/receipts.emit` writes to stdout, exactly once
  per command. Everything else (progress, logs, warnings) goes to stderr or the job log. Never
  `print()` elsewhere.
- **Every error has a code and a hint.** Raise `UsageError` (exit 2), `EnvironmentProblem`
  (exit 3) or `InputProblem` (per-recording failure). Codes are snake_case and stable: agents
  branch on them, and the skill's troubleshooting table lists them.
- **The Markdown format is a contract.** `writers/markdown.py` and `tests/unit/test_writers.py`
  define `pytranscribe-md/1`. Adding a front-matter key at the end is allowed; anything else
  (renaming, reordering, a new body element) is a breaking change: bump
  `config.MARKDOWN_FORMAT` and update SPEC.md 5.2 and `skill/reference/output-format.md`.
  The same applies to the JSON schema (`config.JSON_SCHEMA`).
- **Writes are atomic.** Use `util.atomic` for anything another process may read (status files,
  transcripts). Readers use `read_json`, which tolerates a file being replaced.
- **One model at a time.** The target GPU has 4 GB. `EngineManager` unloads before loading;
  the pipeline unloads before measuring free memory (`_free_device`).
- **No network while transcribing.** `cli.main` calls `offline.apply()` before any command runs:
  Hugging Face offline mode for everything except `models download` (the only command with
  `downloads=True`), and telemetry off for all (pyannote.audio 4 reports usage by default).
  Load models with `local_files_only=True` or from a local folder; never add a download or
  any other network call to the transcription path.
- **Heavy imports are lazy.** `faster_whisper`, `ctranslate2`, `torch` and `pyannote` are
  imported inside functions, so `--help`, `status` and `probe` stay fast and the base install
  works without the speakers extra. `gpu.setup_cuda_dll_paths()` must run before `ctranslate2`
  is imported.
- **Work is resumable.** A step stores its result in the work folder before the next step
  starts. When adding a slow step, cache its result the same way.
- **Logic stays pure where possible.** Put decisions in functions that take data and return
  data (see the pure modules in section 2), and keep I/O at the edges. That is what makes the
  unit tests fast.
- **Comments explain why.** Docstrings say what a function is for and anything surprising;
  inline comments explain decisions (with sources for numbers in `config.py`).

## 6. Extending PyTranscribe

### Add a CLI command

1. Create `src/pytranscribe/cli/commands/<name>.py` with `add_arguments`, `run` (returns an
   `Outcome`; build the receipt with `receipts.base`) and `COMMAND = CommandSpec(...)`.
   Write complete help texts with examples: agents read `--help`.
2. Register it in `cli/commands/__init__.py:all_commands`.
3. Add tests in `tests/unit/test_cli.py` (receipt fields, exit codes).
4. Document it in `skill/SKILL.md` if agents should use it.

### Add or change a model

Models live in `model_catalog.CATALOG`. A Whisper-family model needs CTranslate2 weights
(`model.bin`) on the revision you name. Check with the Hugging Face API, as KBLab's
`standard` tag lacks them (the default branch has them):
`https://huggingface.co/api/models/<repo>/tree/<revision>`.
Measure its GPU memory with `scripts/benchmark.py` and set `vram_gb`. If it should be chosen
automatically, extend `choose_model` and its tests in `tests/unit/test_language_and_models.py`.

If a model has no usable CTranslate2 file on the Hub, set `convert=True` (as for
`kb-large-strict`, whose `strict` tag reuses the standard `model.bin`). `models download` then
fetches the transformers weights, converts them into `<app home>/models/<key>` with CTranslate2's
`TransformersConverter` (needs the `strict` extra) and deletes the downloaded originals; the
engine loads the local folder. Such models are opt-in: `transcribe` checks them up front with
`model_store.require_installed`, and `models remove` deletes them.

### Add a language

1. Add the code to `config.SUPPORTED_LANGUAGES` (detection is restricted to this list).
2. Add the model(s) to the catalog and a branch in `choose_model`.
3. Add the choice to `request.LANGUAGE_CHOICES`, and boilerplate patterns for the language to
   `quality.py` if Whisper invents typical phrases in it.
4. Add an integration sample in `tests/integration/test_real_models.py`.

### Add an engine backend

Implement the `engine.base.Engine` protocol (`language_probabilities`, `transcribe`,
`count_tokens`, `close`, attribute `choice`), raising `GpuOutOfMemory`/`GpuFailure` for GPU
trouble. Return it from a factory and pass that to `EngineManager` (or change
`default_engine_factory`). The pipeline needs no changes.

### Add an output format (for example SRT subtitles)

Add `writers/<format>.py` with `render(transcript) -> str`, a path in
`paths.OutputPaths`/`output_paths`, and a write step in `writers.write_transcript` (keep the JSON
first; record the new file's hash in the JSON `outputs` if edits should be detected). Add a
`--format`-style option if it should be optional, and tests in `tests/unit/test_writers.py`.

### Add a quality rule

Add a pattern to `_REMOVE`/`_SUSPECT` or a check in `quality.flag_segments`, plus a label in
`FLAG_LABELS` for a new flag, and tests in `tests/unit/test_quality_and_paragraphs.py`. New
flags appear in the Markdown as `⚠ (label)`; list them in `skill/reference/output-format.md`.

### Change the speaker-labelling backend

Implement `speakers.Diarizer` and return it from `speakers.create_diarizer`. The assignment
logic in `speakers/assign.py` stays as is.

## 7. Testing

- **Unit tests** (`tests/unit/`, default `pytest` run) use fakes from `tests/fakes.py`:
  `FakeEngine` produces segments with predictable text (`"Mening 5."` at 5 s),
  `FakeEngineFactory` records which models were loaded and can simulate out-of-memory errors,
  `FakeDiarizer` alternates two speakers, `every_n_seconds` fakes VAD. Real ffmpeg is used
  (tests are skipped without it). `fake_services()` assembles them into `PipelineServices`.
- **The `use_fakes` fixture** makes `run_job` (and so the CLI) use fakes by patching
  `jobs.runner.default_services`.
- **Every test gets its own app folder** (`PYTRANSCRIBE_HOME`, autouse fixture in
  `tests/conftest.py`), so tests never touch real jobs or history.
- **Integration tests** (`tests/integration/`, `pytest -m slow`) run real models on
  public-domain LibriVox recordings, downloaded on demand into `tests/data/cache/`
  (git-ignored). They skip when models are not downloaded.
- Write a unit test for every bug fix that reproduces the bug first (see
  `test_free_memory_is_measured_with_no_model_loaded` for an example).

## 8. Benchmarks and tuning

`scripts/benchmark.py RECORDING --language sv|en` runs several model/setting combinations on
the same audio and prints speed (real-time factor), peak GPU memory and word differences
against the first configuration. Results from the target machine are recorded in
[benchmarks.md](benchmarks.md). They set:

- `ModelSpec.vram_gb` (free memory needed to pick a model automatically),
- `_GPU_BATCH_SIZE` / `_CPU_BATCH_SIZE` in `model_catalog.py`,
- `DEFAULT_REALTIME_FACTOR` in `estimate.py` (estimates improve with use anyway, since every
  run is recorded in `history.jsonl`).

Re-run the benchmark after changing models, drivers or library versions.

## 9. Windows notes

- **CUDA libraries** come from the `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` wheels.
  `gpu.setup_cuda_dll_paths()` adds their `bin` folders to the DLL search path and `PATH`
  before CTranslate2 loads. If a CTranslate2 release moves to CUDA 13, switch these wheels
  to the matching `-cu13` packages and re-run `doctor`.
- **File locking:** Windows cannot replace a file another process has open, so
  `atomic_write_text` retries `os.replace` briefly, and `read_json` retries reads.
- **Background workers** are started with `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP` and,
  if allowed, `CREATE_BREAKAWAY_FROM_JOB`, so they survive the agent's shell. Liveness is
  checked with `OpenProcess`/`GetExitCodeProcess` plus a heartbeat.
- **Console encoding:** `cli.main` reconfigures stdout/stderr to UTF-8, so receipts with
  Swedish letters are valid UTF-8 whatever the console code page.
- **Hugging Face cache:** huggingface-hub 2.x stores blobs in nested folders and links them;
  `du` without `-L` underestimates model sizes. `model_store.model_status` reports real sizes.

## 10. Releasing a new version

1. Bump `version` in `pyproject.toml` and `__version__` in `src/pytranscribe/__init__.py`.
2. If the Markdown or JSON format changed, bump `MARKDOWN_FORMAT`/`JSON_SCHEMA` in
   `config.py` and update SPEC.md and `skill/reference/output-format.md`.
3. Update `skill/SKILL.md` for any behaviour agents rely on.
4. Run `uv run ruff check src tests`, `uv run mypy`, `uv run pytest`, and `uv run pytest -m slow`.
5. Reinstall if dependencies changed (`uv tool install --editable ".[speakers]" --force`), then
   `pytranscribe install-skill` (`doctor` warns when the installed skill is out of date).
