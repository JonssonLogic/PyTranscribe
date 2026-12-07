# PyTranscribe

Local transcription of Swedish and English recordings (lectures, seminars, interviews) into
Markdown, built to be driven by AI agents.

- **Swedish** is transcribed with [KB-Whisper](https://huggingface.co/KBLab/kb-whisper-large)
  from the National Library of Sweden, which makes about half as many errors on Swedish as
  OpenAI's largest Whisper. **English** uses Whisper large-v3-turbo. The language is detected
  per recording.
- **Everything runs on your machine** (NVIDIA GPU, or the CPU). Nothing is uploaded.
- **Markdown transcripts** with a timestamp per paragraph, ⚠ marks on doubtful passages and
  optional speaker labels, plus a JSON companion with full detail.
- **Agent-friendly**: one JSON receipt per command, documented exit codes, background jobs that
  fit agent timeouts, safe re-runs, resume after interruption, and an Agent Skill for Claude
  Code, Codex and Gemini CLI.

The design is described in [SPEC.md](SPEC.md); the code in the
[developer guide](docs/developer-guide.md).

## Requirements

- Windows 11 (the tool is developed and tested there; Linux should work, macOS without GPU).
- [uv](https://docs.astral.sh/uv/) (installs Python 3.13 for the tool if needed).
- [ffmpeg](https://ffmpeg.org/) on PATH: `winget install Gyan.FFmpeg`.
- Recommended: an NVIDIA GPU with at least 2 GB free memory (3 GB for the largest Swedish model).
  Without one, transcription runs on the CPU, several times slower.
- About 10 GB disk space (models 6 GB, Python packages 3–4 GB).

## Installation

```powershell
git clone https://github.com/JonssonLogic/PyTranscribe.git
cd PyTranscribe
uv tool install --editable ".[speakers]"   # puts `pytranscribe` on PATH for every terminal and agent
pytranscribe doctor                        # checks ffmpeg, GPU, CUDA libraries, models
pytranscribe models download               # KB-Whisper large + medium, Whisper turbo (~6 GB, once)
pytranscribe install-skill                 # teaches Claude Code, Codex and Gemini CLI to use it
```

`--editable` means the installed command runs the code in this folder, so pulling changes is
enough to update. The `[speakers]` part adds speaker labelling (PyTorch, pyannote); leave it out
for a smaller install.

## Usage

```powershell
pytranscribe transcribe "Föreläsning 3.mp4"
```

writes `Föreläsning 3.transcript.md` and `Föreläsning 3.transcript.json` next to the recording.
Progress appears on the terminal; the final result is a JSON receipt.

```powershell
pytranscribe transcribe C:\Kurser\Statistik --recursive            # a whole folder
pytranscribe transcribe talk.m4a --language en                     # skip language detection
pytranscribe transcribe lecture.mp4 --terms "ANOVA, p-värde, Bayes"   # domain terms
pytranscribe transcribe seminar.mp4 --speakers --num-speakers 3    # who said what
pytranscribe transcribe interview.wav --style strict               # verbatim Swedish (opt-in, see below)
pytranscribe probe lecture.mp4       # duration and estimated time, without transcribing
pytranscribe status                  # recent jobs
```

Every command has `--help` with all options and examples.

**Glossary.** A file named `pytranscribe-glossary.txt` (one term per line, `#` for comments)
in a course folder is used for every recording in that folder. It helps with names and jargon,
including English terms in Swedish lectures.

**Re-running is cheap.** A recording with an up-to-date transcript is skipped. A transcript you
edited by hand is never overwritten unless you add `--force`.

**Long recordings.** A 90-minute Swedish lecture takes about 15 minutes on a 4 GB laptop GPU
(English about 5; `--quality fast` about 4; see [benchmarks](docs/benchmarks.md)). Agents run it
as a background job: `pytranscribe transcribe FILE --wait 540` returns within 9 minutes, then
`pytranscribe status JOB --wait 540` until it is done. If a run is interrupted (closed terminal,
reboot), running the same command again continues where it stopped.

## The transcript

```markdown
---
format: pytranscribe-md/1
title: Föreläsning 3
source: Föreläsning 3.mp4
duration: "01:32:10"
language: sv
...
flagged_passages: 2
transcribed: 2026-10-09T17:20:00+02:00
tool: pytranscribe 0.1.0
---

# Föreläsning 3

[00:00:12] Välkomna tillbaka. Idag ska vi prata om linjär regression ...

[00:14:03] ⚠ (low confidence) ... det här kallas heteroskedasticitet ...
```

The format is stable and versioned (`format:`), so it can be processed by scripts. The full
description is in [SPEC.md section 5.2](SPEC.md) and
[the skill reference](src/pytranscribe/skill/reference/output-format.md).

## Speaker labels: one-time setup

The speaker-labelling model ([pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1))
is free but gated:

1. Create a free account at <https://huggingface.co> and accept the conditions on the model page.
2. Create a *read* token at <https://huggingface.co/settings/tokens> and log in:
   `uvx --from huggingface-hub hf auth login`. This stores the token on this PC; it is only
   used to download the model.
3. `pytranscribe models download speakers` (about 30 MB). After this, speaker labels work
   offline, and you can log out again (`uvx --from huggingface-hub hf auth logout`).

Speaker labelling runs on the CPU and adds a few minutes per hour of audio.

## Verbatim Swedish (opt-in)

The default Swedish style is clean and faithful. KB-Whisper also has a *strict* (verbatim) style
that keeps spoken words such as "ju", repetitions and false starts: useful for interviews or exact
quotes. KBLab publishes it only in PyTorch format, so PyTranscribe converts it once, locally:

```powershell
uv tool install --editable ".[speakers,strict]" --force   # adds the conversion packages
pytranscribe models download kb-large-strict             # ~3 GB download, converted once
pytranscribe transcribe interview.wav --style strict
pytranscribe models remove kb-large-strict               # frees the ~3 GB again
```

The downloaded originals are deleted after the conversion, so about 3 GB stays on disk. On a
71-minute lecture, strict kept about 2 % more words (mostly spoken words like "ju") at the same
accuracy as the standard style (see [benchmarks](docs/benchmarks.md)).

## Offline use

PyTranscribe never sends recordings or transcripts anywhere, and transcribing makes no network
requests at all:

- Every command except `pytranscribe models download` runs with Hugging Face's offline mode
  forced on, so models are read from the local cache only. A missing model is an error
  (`model_missing`) that names the download command; nothing is downloaded behind your back.
- Telemetry is switched off for every command. This includes pyannote's usage reporting,
  which is on by default in pyannote.audio 4.
- `pytranscribe models download` is the only step that uses the internet. Run it once; after
  that the tool works without a network connection. `pytranscribe doctor` reports the
  offline state.

## Updating and uninstalling

```powershell
git pull                                               # editable install: code updates apply directly
uv tool install --editable ".[speakers]" --force       # only needed when dependencies changed
pytranscribe install-skill                             # refresh the agent skill
pytranscribe models remove NAME                        # delete a model you no longer need
uv tool uninstall pytranscribe                         # remove the command
```

App data (job logs, resumable work files) lives in `%LOCALAPPDATA%\pytranscribe`; models in
`%USERPROFILE%\.cache\huggingface`.

## Models and licences

| Model | Used for | Licence |
|---|---|---|
| [KBLab/kb-whisper-large, -medium](https://huggingface.co/KBLab/kb-whisper-large) | Swedish | Apache-2.0 |
| [Whisper large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) (CTranslate2 conversion) | English, language detection | MIT |
| [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | Speaker labels (optional) | CC-BY-4.0 |

The transcription engine is [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT)
on [CTranslate2](https://github.com/OpenNMT/CTranslate2) (MIT).

PyTranscribe itself is released under the [MIT licence](LICENSE). The models are not part of
this repository; they are downloaded from Hugging Face under their own licences (table above).

## Development

See [docs/developer-guide.md](docs/developer-guide.md) and [AGENTS.md](AGENTS.md).

```powershell
uv sync --all-extras
uv run pytest            # unit tests
uv run pytest -m slow    # with real models
```
