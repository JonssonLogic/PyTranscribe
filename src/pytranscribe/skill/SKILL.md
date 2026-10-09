---
name: pytranscribe
description: Transcribe audio and video recordings (lectures, seminars, interviews, meetings) in Swedish or English into timestamped Markdown transcripts, locally with the `pytranscribe` command. Use when the user wants a recording transcribed, needs the text of an audio or video file, or wants notes, summaries or quotes from a recording that has no transcript yet.
---

# PyTranscribe

`pytranscribe` turns recordings into Markdown transcripts on this machine, fully offline:
nothing is uploaded and transcribing makes no network requests.
Swedish is transcribed with KB-Whisper (National Library of Sweden), English with Whisper
large-v3-turbo. The language is detected per recording.

## Quick start

```bash
pytranscribe transcribe "C:/path/to/Föreläsning 3.mp4" --wait 540
```

- Writes `Föreläsning 3.transcript.md` (the transcript: read this) and
  `Föreläsning 3.transcript.json` (extra detail) next to the recording.
- Prints one JSON receipt on stdout; progress goes to stderr.
- Give your shell command a timeout longer than the wait, e.g. 600000 ms in Claude Code.
- Quote paths: they often contain spaces and Swedish letters.

## Long recordings: wait in slices

On the GPU it was built on, a 90-minute Swedish lecture takes about 15 minutes (English about 5,
`--quality fast` about 4); on a CPU-only machine about an hour. A 10-minute clip takes 1–2 minutes.
Never block longer than your shell allows:

1. `pytranscribe transcribe FILE --wait 540` returns within 9 minutes, finished or not.
2. If the receipt has `"state": "running"` or `"queued"` (exit code 10), run the exact command in
   its `"next"` field (`pytranscribe status JOB --wait 540`). Repeat until `"state"` is `"done"`.

Alternative in Claude Code: run `pytranscribe transcribe FILE` without `--wait` as a background
task (`run_in_background: true`) and read the receipt when you are notified.

To know in advance how long it takes: `pytranscribe probe FILE` (fast, loads no models) reports
duration, whether a transcript already exists, and an estimated processing time.

## The receipt (stdout)

```json
{"ok": true, "state": "done", "job": "20261009-172000-123ab",
 "summary": {"done": 1, "skipped": 0, "failed": 0},
 "results": [{"source": "...mp4", "status": "done", "markdown": "...transcript.md",
              "language": "sv", "duration_s": 5530.0, "flags": 2, "model": "kb-large",
              "error": null, "warnings": []}],
 "next": null, "error": null}
```

- `results[].status`: `done`, `skipped` (an up-to-date transcript already existed) or `failed`
  (see `results[].error.code` and `.hint`).
- `results[].warnings`: read them, e.g. uncertain language detection or dropped glossary terms.

## Reading a transcript

```markdown
---
format: pytranscribe-md/1
title: Föreläsning 3
duration: "01:32:10"
language: sv
language_uncertain: false
speakers: []
flagged_passages: 2
...
---

# Föreläsning 3

[00:00:12] Välkomna tillbaka. Idag ska vi prata om linjär regression ...

[00:14:03] ⚠ (low confidence) ... det här kallas heteroskedasticitet ...

[00:41:10] **Speaker 2:** Har du en fråga där?   ← only with --speakers
```

- Every paragraph starts with its timestamp. Cite passages by it ("at 00:14:03").
- ⚠ marks doubtful text (`low confidence`, `repetition`, `possible hallucination`). Say so when
  you quote it, and do not build conclusions on it alone.
- `language_uncertain: true`: check that the text is in the expected language. If it is wrong,
  re-run with `--language sv` or `--language en` plus `--force`.
- Read the Markdown, not the JSON (several times larger). A 90-minute lecture is about
  15–25k tokens; read long transcripts in parts. The JSON is only for word timings and
  confidence values; see [reference/output-format.md](reference/output-format.md).

## Options

| Option | Use |
|---|---|
| `--language sv\|en` | Skip detection when you know the language. |
| `--terms "a, b"` / `--glossary FILE` | Domain terms and names (see below). |
| `--speakers`, `--num-speakers N` | Label who speaks (`**Speaker 1:**`). |
| `--style strict` | Swedish verbatim style (keeps spoken words such as "ju" and repetitions); default is clean `standard`. Opt-in: if it fails with `model_missing`, pass the hint on to the user. |
| `--quality best\|fast` | `best`: always KB-Whisper large (slow if it must run on the CPU). `fast`: medium, batched; about 3x faster, slightly less accurate. Default `auto` picks large when GPU memory allows. |
| `--force` | Transcribe again although an up-to-date transcript exists. |
| `--recursive`, `--out DIR` | Process folders; write transcripts elsewhere. |
| `--words` | Add per-word timestamps to the JSON. |

Folders and globs are accepted: `pytranscribe transcribe "C:/Kurser/Statistik" --recursive --wait 540`.

## Glossary: better names and jargon

Before transcribing a course's lectures, collect names, technical terms and English jargon from
the slides, syllabus or the user. Put them one per line in `pytranscribe-glossary.txt` in the
recordings' folder (picked up automatically), or pass `--terms "ANOVA, p-värde, Kolmogorov"`.
Keep it short: about 40 terms fit; extra terms are dropped with a warning. Changing the glossary
makes existing transcripts out of date, so the next run transcribes them again.

## Speaker labels

`--speakers` labels speakers `Speaker 1`, `Speaker 2`, ... in order of appearance. These are not
names; infer who is who from context (in a lecture, the lecturer usually speaks most). Add
`--num-speakers N` when you know the count. It needs a one-time setup by the user; if the receipt
error code starts with `speakers_`, pass its hint on to the user rather than trying to fix it.

## Exit codes

| Code | Meaning | What to do |
|---|---|---|
| 0 | Done (or skipped) | Read the transcripts. |
| 1 | Some recordings failed, or the job was interrupted | Check `results[].error`; for `worker_stopped`, run the same command again (it resumes). |
| 2 | Invalid command line, unknown job | Fix the command (see `--help`). |
| 3 | Environment problem | Run `pytranscribe doctor` and follow its hints. |
| 10 | Still running or queued | Run the command in `next`. |
| 130 | Cancelled | Run the same command again to resume. |

## Rules

- Re-running the same command is free: finished recordings are `skipped`.
- Error `transcript_edited` means the user changed the transcript. Ask before using `--force`,
  which would overwrite their edits.
- Do not start several transcriptions in parallel. They queue for the one GPU anyway; one command
  with several files or a folder is simpler.
- The tool only transcribes. Summaries, notes and translations are your job, from the `.transcript.md`.
- Problems: `pytranscribe doctor`, then [reference/troubleshooting.md](reference/troubleshooting.md).
