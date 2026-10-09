# PyTranscribe — v1 specification

**Status:** approved 2026-10-09; implemented in v0.1.0 (deviations from the draft are marked *Implementation note*).
**Readers:** the owner (to approve) and the coding agent that implements it.

## 1. Summary

PyTranscribe is a local command-line tool that turns audio and video recordings (lectures, seminars, interviews) in **Swedish or English** into Markdown transcripts that AI agents can read, quote and process further. Its primary users are coding agents (Claude Code, Codex, Gemini CLI and other tools that support Agent Skills), so every interface choice favours them:

- one JSON result on stdout;
- documented exit codes;
- safe re-runs;
- a background-job pattern that fits agent shell timeouts.

Everything runs on this laptop. No audio or text leaves the machine.

### Agreed decisions

| Topic | Decision |
|---|---|
| Where it runs | Local only: NVIDIA GPU, CPU fallback |
| Swedish recordings | KB-Whisper from the National Library of Sweden (large if it fits in GPU memory, else medium), "standard" style |
| English recordings | OpenAI Whisper large-v3-turbo |
| Languages | One language per recording, detected automatically. Swedish recordings may contain English terms (glossary support) |
| Speaker labels | Off by default, enabled per job with `--speakers` |
| Agent integration | Command-line tool + Agent Skill (`SKILL.md`). No MCP server |
| Transcript format | Markdown: it is the transcript itself and the format used for later processing. A JSON companion keeps extra detail for programs |
| Output location | Next to the recording |
| Extras | None in v1 |

### Choices made on your behalf (please check)

1. **File names.** Output files are named `<recording>.transcript.md` and `<recording>.transcript.json`, so they never overwrite your own `<recording>.md` notes.
2. **English model.** English uses Whisper **large-v3-turbo** instead of the full large-v3. English accuracy is nearly the same, it needs about half the GPU memory and it runs much faster. It also handles language detection.
3. **Command reply.** When a command finishes, it prints a short JSON receipt on stdout (status, file paths, language, number of flagged passages) that agents can parse reliably. The receipt is not the transcript; the transcript is the Markdown file. Human-readable progress goes to stderr.
4. **Course glossary.** A file named `pytranscribe-glossary.txt` in a recording's folder is applied automatically, giving one glossary per course folder.
5. **No PyTorch in the base install.** Speaker labelling is an optional extra that runs on the CPU. That saves about 3 GB of GPU PyTorch libraries at the cost of speed.
6. **Styles.** KB-Whisper's "subtitle" style is left out, because KBLab doesn't publish it in the format the engine needs. "Strict" (verbatim) is available via `--style strict`.

## 2. Scope

**In v1**

- Local audio and video files in any format ffmpeg reads (mp3, m4a, wav, flac, ogg, opus, mp4, mkv, mov, webm, …): single files, several files, or folders.
- Automatic per-recording language detection (sv/en), with a `--language` override.
- Transcription with silence skipping and hallucination safeguards.
- Glossary of domain terms.
- Optional speaker labels.
- A Markdown transcript next to each recording, in a stable format for later processing, with flags on passages that need checking. A JSON companion holds extra detail.
- Background jobs with progress, waiting, queueing and resume after interruption.
- Environment check (`doctor`) and model pre-download for offline use.
- Agent Skill plus an installer for Claude Code, Codex and Gemini CLI.

**Not in v1** (by decision; can be added later)

- Cloud transcription services.
- Downloading from URLs.
- Slide images from lecture videos.
- Subtitle files (SRT/VTT).
- Language switching within one recording.
- Summaries, notes and translation. The agent does these from the transcript.
- MCP server, watch folders, scheduled runs.

## 3. Transcription engine

### 3.1 Models

| Used for | Model | Download | Why |
|---|---|---|---|
| Swedish, default | `KBLab/kb-whisper-large` (default branch = `standard` style) | 3.1 GB | Word error rate 5.4 / 4.1 / 5.2 on FLEURS / Common Voice / NST, vs 7.8 / 9.5 / 11.3 for OpenAI Whisper large-v3 |
| Swedish, when GPU memory is short | `KBLab/kb-whisper-medium` | 1.5 GB | 6.6 / 5.4 / 5.8, still better than OpenAI's largest model |
| Swedish, `--style strict` | `KBLab/kb-whisper-large` (revision `strict`) | 3.1 GB, on first use | Closest to verbatim |

*Implementation note:* KBLab's `strict` tag only has the strict weights as `model.safetensors`; its CTranslate2 `model.bin` is a copy of the standard one (for large and medium). So the strict style is **opt-in**: the `strict` install extra plus `pytranscribe models download kb-large-strict` convert the strict weights locally into `%LOCALAPPDATA%\pytranscribe\models\kb-large-strict` (the downloaded originals are deleted afterwards), and `pytranscribe models remove` deletes it again. Without it, `--style strict` fails at once with `model_missing`. There is no medium strict model: on a GPU without enough free memory, strict runs on the CPU. On a real lecture, strict gave ~2 % more words (spoken words like "ju") at the same accuracy.
| English, and language detection | Whisper `large-v3-turbo` (faster-whisper alias for `mobiuslabsgmbh/faster-whisper-large-v3-turbo`) | 1.6 GB | Strong English, small and fast |
| Speaker labels (optional) | `pyannote/speaker-diarization-community-1` | < 0.1 GB | Free (CC-BY-4.0); offline after a one-time gated download |

**Engine:** faster-whisper 1.2.x on CTranslate2 4.8.x, the engine KBLab documents for KB-Whisper. It provides:

- Silero VAD v6 (voice activity detection, which finds where people speak);
- glossary "hotwords";
- word timestamps;
- batched inference.

It needs no PyTorch.

**Considered and rejected:**

| Option | Reason |
|---|---|
| NVIDIA Parakeet v3 / Canary v2 | Weaker Swedish: about 15 % and 10 % word error rate on FLEURS |
| Qwen3-ASR | Swedish is listed but unbenchmarked |
| Microsoft VibeVoice-ASR | 7–9 billion parameters; doesn't fit in 4 GB |
| Cohere Transcribe | No Swedish |
| WhisperX as a dependency | Always pulls in PyTorch and pins versions. Its ideas are reused instead |

whisper.cpp, with KBLab's 1.1 GB quantised file, is plan B if KB-Whisper large won't fit in GPU memory under CTranslate2.

### 3.2 Hardware and automatic model choice

Target machine: NVIDIA RTX A2000 Laptop GPU (4 GB; about 1.3 GB was used by other apps when checked), Intel i7-11850H (8 cores), 32 GB RAM, Windows 11.

`--quality auto` (the default) decides when a job starts, using free GPU memory read via NVML:

1. GPU with enough free memory for large → KB-Whisper large, `int8_float16`. The threshold is set by the benchmark; about 3 GB is expected.
2. GPU with less free memory → KB-Whisper medium, `int8_float16`.
3. No usable GPU → KB-Whisper medium on CPU, `int8`.
4. Out-of-memory error during a job → switch to the next smaller option and continue from the last checkpoint. The switch is recorded in the output.

`--quality best` forces large, even on the CPU where it is slow. `--quality fast` uses medium with greedy decoding. English always uses turbo. Beam size, batch size and thresholds are fixed by the M1 benchmark (§8). Rough expectation until measured: a 90-minute lecture takes 15–30 minutes on the GPU.

*Implementation note (measured, see docs/benchmarks.md):* KB-Whisper large needs 2.5 GB of free GPU memory (not 3 GB) and runs at 7x real time, so a 90-minute Swedish lecture takes about 13–15 minutes; English about 5. Sequential decoding stays the default; `--quality fast` became KB-Whisper medium with batched decoding (26x real time) when about 2.2 GB is free, else greedy decoding.

### 3.3 Pipeline per recording

1. **Probe** with ffprobe: duration and audio streams. No audio means an input error.
2. **Decode** the default audio stream to 16 kHz mono with ffmpeg.
   *Implementation note:* only the audio stream is decoded (a video's picture never is). It is stored
   in the work folder as lossless FLAC, 16 kHz mono, 16 bit: about 67 MB per hour of speech instead of
   230 MB as raw float32. 16 bit is also the input format of OpenAI's reference Whisper code. The file
   is deleted with the work folder once the transcript is written.
3. **Find speech** with Silero VAD.
4. **Detect the language** (§3.4), unless `--language` is given.
5. **Transcribe** in work units of about 10 minutes, cut at pauses. Each finished unit goes into a checkpoint, so an interrupted job resumes where it stopped. Settings:
   - fixed language;
   - `condition_on_previous_text=False`, which KBLab recommends against hallucinations, and which also means cutting into units costs no accuracy;
   - VAD filter on;
   - beam search with temperature fallback;
   - glossary as hotwords;
   - batched inference where GPU memory allows.
6. **Add speaker labels**, only with `--speakers` (§3.7).
7. **Post-process**: add quality flags (§3.5) and form paragraphs. A new paragraph starts at a pause of 2 s or more, at a speaker change, or after about 90 s.
8. **Write** both output files atomically (temporary file, then rename), then delete the checkpoint.
9. **Report** the JSON result on stdout.

### 3.4 Language detection

Whisper normally judges the language from the first 30 seconds, which in a lecture is often silence or chatter. Instead:

- Take five 30-second speech windows spread across the whole recording.
- Run turbo's language detection on each, keep only the Swedish and English probabilities (so Swedish isn't mistaken for Norwegian or Danish), and average them.
- If confidence is 0.80 or higher, use the winner. If it is lower, still use the winner, but mark the transcript `language_uncertain` and suggest `--language` in the result.
- The language, its probability and how it was decided are recorded in both output files.

### 3.5 Hallucinations and quality flags

Whisper-type models sometimes write text during silence or noise, or get stuck repeating a phrase.

**Prevention:** VAD before decoding, `condition_on_previous_text=False`, and Whisper's standard fallback thresholds: compression ratio 2.4, average log-probability −1.0, no-speech probability 0.6.

**Flags per segment.** Flagged text stays in the transcript and is listed in the JSON:

- `low_confidence`: average log-probability below −1.0.
- `repetition`: compression ratio above 2.4, or the same sentence three or more times in a row.
- `possible_hallucination`: text produced despite a high no-speech probability.

**Known boilerplate.** Whisper often invents subtitle credits in silence ("Undertexter från Amara.org-gemenskapen", "Textning.nu", "Thanks for watching", …). These are removed and logged in the JSON.

The Markdown marks flagged paragraphs with ⚠ and the front matter gives a count, so an agent knows where not to trust the text.

### 3.6 Glossary

- Sources:
  - `--glossary FILE`: UTF-8, one term per line, `#` for comments.
  - `--terms "term1, term2"`.
  - an automatic `pytranscribe-glossary.txt` in the recording's folder.
- Terms are passed as faster-whisper `hotwords`, which go into the prompt for every 30-second window. `initial_prompt` would only affect the first window when `condition_on_previous_text=False`.
- The model accepts about 220 prompt tokens. Longer glossaries are truncated with a warning.
- Typical use: an agent builds the glossary from slides or the course page, with names, technical terms and English jargon used in Swedish lectures.

### 3.7 Speaker labels (opt-in)

- `--speakers` turns labelling on. `--num-speakers N`, or `--min-speakers` / `--max-speakers`, constrain the count.
- pyannote `speaker-diarization-community-1` (pyannote.audio 4.x) runs after transcription, on the CPU by default, with the audio passed in memory.
- Its "exclusive" output (one speaker at a time) plus word timestamps give each word a speaker. Segments are split where the speaker changes.
- Labels are `Speaker 1`, `Speaker 2`, … in order of first appearance. Agents can rename them in their own notes.
- One-time setup: accept the model's conditions on Hugging Face and provide a token (`HF_TOKEN` or `hf auth login`). After that it works offline. `doctor` checks this.
- It is installed as the extra `pytranscribe[speakers]`. Without the extra, `--speakers` fails with exit code 3 and prints the command that fixes it.

## 4. Agent interface

### 4.1 Commands

| Command | Purpose |
|---|---|
| `pytranscribe transcribe PATH…` | Transcribe files and/or folders. Blocks until done unless `--wait` is given |
| `pytranscribe status [JOB\|latest] [--wait SECONDS]` | Progress or result of a job (or the most recent one), or a list of recent jobs. Can wait for completion |
| `pytranscribe probe PATH…` | Duration, audio streams, whether an up-to-date transcript exists, estimated processing time. Loads no models |
| `pytranscribe doctor` | Checks ffmpeg, GPU libraries, free GPU memory, downloaded models, disk space and speaker-label setup |
| `pytranscribe models list` / `download [NAME…]` | Show or pre-download models for offline use |
| `pytranscribe install-skill [--target DIR]` | Install the Agent Skill for the agents on this machine |

`transcribe` options:

| Option | Default | Meaning |
|---|---|---|
| `--language auto\|sv\|en` | `auto` | Skip detection when the language is known |
| `--style standard\|strict` | `standard` | Swedish transcription style |
| `--quality auto\|best\|fast` | `auto` | Model choice (§3.2) |
| `--device auto\|cuda\|cpu` | `auto` | |
| `--glossary FILE`, `--terms TEXT` | — | §3.6 |
| `--speakers`, `--num-speakers`, `--min-speakers`, `--max-speakers` | off | §3.7 |
| `--out DIR` | next to the recording | Subfolders are mirrored |
| `--recursive` | off | Include subfolders |
| `--force` | off | Redo even if an up-to-date transcript exists |
| `--wait SECONDS` | — | Run as a background job. Return when done or after SECONDS (0 = immediately) |
| `--words` | off | Include per-word timestamps in the JSON (always computed with `--speakers`) |
| `--quiet` | off | No progress output on stderr |

### 4.2 Output contract

**stdout:** exactly one UTF-8 JSON document per command, whatever the Windows console code page. It is a short receipt that points to the Markdown transcript, not the transcript itself. For `transcribe` and `status`:

```json
{"ok": true, "command": "transcribe", "version": "0.1.0",
 "job": "…", "state": "done|running|queued|failed|interrupted|cancelled",
 "progress": {"percent": 42, "eta_s": 540, "stage": "transcribing"},
 "summary": {"done": 1, "skipped": 0, "failed": 0},
 "results": [{"source": "…", "status": "done|skipped|failed",
              "markdown": "…", "json": "…", "language": "sv",
              "duration_s": 5530, "flags": 2, "model": "kb-large", "error": null, "warnings": []}],
 "next": null, "log": "…", "error": null}
```

*Implementation note:* `next` holds the exact command to run while a job is still going
(`pytranscribe status JOB --wait 540`); `summary` counts the per-recording outcomes.

**stderr:** human-readable progress (e.g. `[ 42%] 00:38:10 / 01:30:00 · ETA 9 min`) and warnings.

**Exit codes:**

| Code | Meaning |
|---|---|
| `0` | Finished successfully (done or skipped) |
| `1` | Finished, but one or more recordings failed. Details per file in the JSON |
| `2` | Invalid usage |
| `3` | Environment problem: ffmpeg, GPU libraries, a model missing while offline, speaker setup |
| `10` | Job still running or queued (only with `--wait` or `status`). Call `status --wait` again |
| `130` | Cancelled |

Every error carries a machine-readable `code` (e.g. `not_found`, `no_audio`, `cuda_libs_missing`) and a one-line `hint` with the fix.

### 4.3 Long recordings and agent timeouts

Agent shell commands time out after roughly 2–10 minutes, and a lecture takes longer. Two patterns are documented in the skill:

1. **Any agent:** `pytranscribe transcribe FILE --wait 540` starts a background job and returns within nine minutes. If the job has finished, it returns the result; otherwise it returns the job id and progress (exit code 10). The agent then repeats `pytranscribe status JOB --wait 540` until `state` is `done`. No sleep loops are needed. The skill tells agents to set their shell timeout above the wait value.
2. **Claude Code alternative:** run the plain, blocking command as a background task. The JSON arrives when it finishes.

Job rules:

- One job runs at a time, because there is one GPU. Later jobs wait with `state: queued`.
- Job files (status, log, checkpoint) live in `%LOCALAPPDATA%\pytranscribe\jobs\<id>\`. Course folders only get the finished transcripts.
- A job interrupted by a crash, reboot or Ctrl+C resumes from its last finished work unit when the same command is run again.

### 4.4 Safe re-runs

A transcript is **up to date** when its JSON records the same source fingerprint and the same settings:

- fingerprint: size, modification time, and a hash of the first and last MiB;
- settings: model, style, language, glossary, speakers.

Up-to-date recordings are skipped with `status: skipped`, so an agent can repeat a command at no cost. `--force` redoes them. A finished transcript is only ever replaced by a newer complete one.

## 5. Output files

### 5.1 Location and names

`Föreläsning 3.mp4` → `Föreläsning 3.transcript.md` and `Föreläsning 3.transcript.json` in the same folder. `--out DIR` uses the same names in another folder.

### 5.2 Markdown transcript (primary format)

The Markdown file is the transcript. Agents read it, and it is the format for later processing. It is self-contained, so processing never needs the JSON. Its structure is a stable, versioned contract that scripts and agents can rely on:

- **Encoding:** UTF-8 without BOM, `\n` line endings.
- **Front matter:** YAML between `---` lines, with the fixed keys shown below. Within a format version, keys may be added but are never renamed or removed.
- **Title:** one `# Title` heading after the front matter.
- **Body:** one paragraph per block, separated by blank lines. Each paragraph starts with its timestamp `[HH:MM:SS]`, then `**Speaker N:**` when speaker labels are on, then `⚠ (reason)` when the passage is flagged, then the text.
- **Nothing else in the body:** no further headings, HTML or tables. A simple pattern such as `^\[(\d{2}:\d{2}:\d{2})\]` finds every paragraph.
- **Version:** `format: pytranscribe-md/1` in the front matter. Breaking changes bump it.

```markdown
---
format: pytranscribe-md/1
title: Föreläsning 3
source: Föreläsning 3.mp4
duration: "01:32:10"
language: sv
language_source: detected
language_probability: 0.99
language_uncertain: false
model: KBLab/kb-whisper-large
style: standard
device: cuda
speakers: []
glossary: pytranscribe-glossary.txt
glossary_terms: 14
flagged_passages: 2
transcribed: 2026-10-09T17:20:00+02:00
tool: pytranscribe 0.1.0
---

# Föreläsning 3

[00:00:12] Välkomna tillbaka. Idag ska vi prata om linjär regression och hur man tolkar ett p-värde …

[00:01:47] Om vi tittar på exemplet från förra veckan …

[00:14:03] ⚠ (low confidence) … det här kallas heteroskedasticitet …
```

With `--speakers`, the front matter lists the speakers (`speakers: [Speaker 1, Speaker 2]`) and paragraphs read `[00:41:10] **Speaker 2:** Har du en fråga där?`

With one timestamp per paragraph, an agent can cite a passage ("at 00:14:03") without paying tokens for a timestamp on every line. A 90-minute lecture comes to roughly 15–25k tokens.

### 5.3 JSON companion (extra detail for programs)

The JSON holds what Markdown can't carry compactly: confidence scores per segment, timing per word, and the fingerprint used to skip finished recordings. Schema `pytranscribe.transcript/1`:

- `source`: path, size, modification time, fingerprint, duration, audio stream used.
- `settings`: language with probabilities and how it was decided, model and revision, device and compute type, beam size, glossary terms, speaker options, tool version.
- `stats`: speech seconds, processing seconds, real-time factor, any fallback taken.
- `quality`: counts, every flag with start/end/reason/excerpt, removed boilerplate.
- `segments`: `id, start, end, text, speaker, avg_logprob, no_speech_prob, compression_ratio, flags[]`, plus `words[]` with `--words` or `--speakers`.
- `paragraphs`: `start, end, speaker, segment_ids[]`. The Markdown is rendered from these.

Breaking changes bump the schema version. The schema is documented in the skill's reference folder.

## 6. Documentation for agents

- **`src/pytranscribe/skill/SKILL.md`** (*Implementation note:* shipped inside the package so the installed tool can always copy it), in the open Agent Skills format (`name` and `description` frontmatter). About 150 lines covering:
  - when to use the tool;
  - the two job patterns;
  - the options agents need;
  - how to read and cite transcripts;
  - writing a glossary;
  - speaker labels;
  - what to do for each exit code.

  Details (output schema, troubleshooting) go in `src/pytranscribe/skill/reference/` and are read only when needed.
- **`pytranscribe install-skill`** copies the skill to:
  - `~/.claude/skills/pytranscribe/` (Claude Code);
  - `~/.codex/skills/pytranscribe/` (Codex);
  - `~/.agents/skills/pytranscribe/` (shared location that Gemini CLI reads).

  `--target DIR` covers other agents. Re-run it after upgrades.
- **`--help`** on every command, complete with examples. Agents fall back on it.
- **`README.md`** for humans: install, first run, examples.
- **`AGENTS.md`**, with `CLAUDE.md` pointing to it, for agents working on PyTranscribe itself: layout, commands, tests, conventions.

## 7. Packaging and installation

- uv-managed Python project with a `src/` layout and a git repository. Python 3.13 is installed; 3.12+ is supported.
- Installed once from this folder with `uv tool install --editable ".[speakers]"`. This puts `pytranscribe` on PATH for every agent and folder; `~/.local/bin` is already on PATH.
- Base dependencies:
  - `faster-whisper` and `ctranslate2`;
  - NVIDIA's pip-packaged CUDA 12 runtime libraries (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`), loaded via `os.add_dll_directory`, so no system-wide CUDA install is needed;
  - `nvidia-ml-py` and `platformdirs`.

  ffmpeg 8 is already installed.
- Extra `speakers`: `pyannote.audio` 4.x with CPU-only PyTorch.
- Models download from Hugging Face on first use or with `models download`. After that everything works offline.

*Implementation note:* stricter than planned. Transcription never downloads: every command except `models download` runs with Hugging Face offline mode forced on (`src/pytranscribe/offline.py`), so a missing model fails with `model_missing` and the download command. Telemetry is off for every command, including pyannote.audio 4's usage reporting to otel.pyannote.ai, which is on by default. The Hugging Face login for speaker labels is needed only by `models download speakers`.

| Disk use | Size |
|---|---|
| Python environment with CUDA libraries | ~1.5–2 GB (to verify) |
| Speaker-label extra | ~1 GB |
| KB-Whisper large + medium | 4.6 GB |
| Whisper large-v3-turbo | 1.6 GB |
| KB-Whisper large, strict style (only if used) | 3.1 GB |
| **Total** | **~9 GB (~12 GB with strict) of 34 GB free** |

## 8. Testing and benchmarks

- **Unit tests** (pytest, no models): the Markdown format contract (front matter keys, paragraph pattern), paragraphing, flags, speaker assignment, fingerprints and skipping, glossary handling, CLI JSON and exit codes.
- **Integration tests** (marked slow; need models): short public-domain Swedish and English clips (e.g. Riksdagen debate audio, LibriVox), downloaded to a local test cache and never committed.
- **Benchmark** (M1):
  - On a 10-minute Swedish clip, measure speed, peak GPU memory and output differences across large/medium × int8_float16/float16 × beam 1/5 × batched/sequential. The results set the `auto` defaults.
  - Spot-check one of your own lecture recordings, including English terms in Swedish speech.
  - Check language detection on all samples.

## 9. Milestones

| | Deliverable | Your involvement |
|---|---|---|
| M0 | Repository, uv project, command skeleton, `doctor` (proves the GPU libraries load) | — |
| M1 | Single-file transcription with language routing, VAD, Markdown and JSON; benchmark sets the defaults | Review a transcript of a real lecture |
| M2 | Agent ergonomics: batches, skip and resume, background jobs with `--wait`, queue, quality flags, glossary, exit codes | — |
| M3 | Speaker labels | Create a Hugging Face token and accept the model's terms |
| M4 | SKILL.md, `install-skill`, README, AGENTS.md; a Claude Code session uses the skill end to end | Final review |

## 10. Risks

| Risk | Mitigation |
|---|---|
| KB-Whisper large doesn't fit alongside other apps' GPU use | Automatic fallback to medium; the benchmark sets the threshold; whisper.cpp as plan B |
| CTranslate2's GPU build needs cuBLAS 12 and cuDNN 9 on Windows (its install page is out of date) | pip-packaged NVIDIA libraries with explicit DLL paths; `doctor` verifies; CPU fallback |
| An agent's sandbox may kill background processes when its shell exits | Detached process creation on Windows. If that is blocked, use the Claude Code background-task pattern; resume on re-run |
| pyannote 4's audio decoding needs FFmpeg DLLs on Windows | Pass audio in memory instead of a file path |
| Language misdetected, e.g. English sent to KB-Whisper, whose English ability is unknown | Multi-window sv/en detection, uncertainty flag, `--language` override |
| Disk space | ~9 GB budget; `doctor` warns below 5 GB free |

## 11. Sources

- KB-Whisper model card and WER table: https://huggingface.co/KBLab/kb-whisper-large
- "Swedish Whispers" (KBLab, Interspeech 2025): https://arxiv.org/abs/2505.17538
- Canary-1B-v2 & Parakeet-TDT-0.6B-v3, per-language FLEURS results: https://arxiv.org/abs/2509.14128
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- pyannote speaker-diarization-community-1: https://huggingface.co/pyannote/speaker-diarization-community-1
- Agent Skills locations:
  - Codex: https://developers.openai.com/codex/skills/create-skill
  - Gemini CLI: https://geminicli.com/docs/cli/skills/
