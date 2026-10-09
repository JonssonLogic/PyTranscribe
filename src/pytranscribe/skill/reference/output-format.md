# PyTranscribe output formats

Reference for the files `pytranscribe transcribe` writes and the receipts it prints. Read this
only when you need details beyond SKILL.md.

## Markdown transcript: `<name>.transcript.md` (format `pytranscribe-md/1`)

The primary output, with a stable structure that scripts may rely on:

- UTF-8 without BOM, `\n` line endings.
- YAML front matter between `---` lines. All keys are always present, in this order. Within a
  format version, keys may be added at the end but are never renamed or removed.
- One `# Title` line (the recording's file name without extension).
- Then one paragraph per block, separated by blank lines. Each paragraph is a single line:

  ```text
  [HH:MM:SS] **Speaker N:** ⚠ (reason, reason) text
  ```

  The speaker part appears only with `--speakers`; the ⚠ part only for flagged passages.
  Nothing else appears in the body. The pattern `^\[(\d{2}:\d{2}:\d{2})\]` finds every
  paragraph.

### Front matter keys

| Key | Example | Meaning |
|---|---|---|
| `format` | `pytranscribe-md/1` | Format version. |
| `title` | `Föreläsning 3` | File name without extension. |
| `source` | `Föreläsning 3.mp4` | The recording's file name. |
| `duration` | `"01:32:10"` | Length of the recording. |
| `language` | `sv` | `sv`, `en`, or `null` when no speech was found. |
| `language_source` | `detected` | `detected`, `user` (`--language`) or `none`. |
| `language_probability` | `0.99` | Detection confidence (`null` unless detected). |
| `language_uncertain` | `false` | `true` when detection was below 0.80. |
| `model` | `KBLab/kb-whisper-large` | Model that transcribed (most of) the recording. |
| `style` | `standard` | Swedish style (`standard`/`strict`); `null` for English. |
| `device` | `cuda` | `cuda` (GPU) or `cpu`. |
| `speakers` | `[Speaker 1, Speaker 2]` | Speaker labels; `[]` without `--speakers`. |
| `glossary` | `pytranscribe-glossary.txt, --terms` | Glossary sources, or `null`. |
| `glossary_terms` | `14` | Number of glossary terms used. |
| `flagged_passages` | `2` | Paragraphs marked with ⚠. |
| `transcribed` | `2026-10-09T17:20:00+02:00` | When the transcript was written. |
| `tool` | `pytranscribe 0.1.0` | Tool version. |

### Flag reasons

- `low confidence`: the model was unsure of the words (average log-probability below -1.0).
- `repetition`: the text repeats itself, a typical failure on noise or music.
- `possible hallucination`: text where the model heard no speech, or a typical invented
  sign-off ("Tack för att ni tittade", "Thanks for watching").

Known invented subtitle credits ("Undertexter från Amara.org-gemenskapen", "Textning.nu", ...)
are removed and listed under `quality.removed` in the JSON.

## JSON companion: `<name>.transcript.json` (schema `pytranscribe.transcript/1`)

| Field | Content |
|---|---|
| `schema`, `tool`, `created`, `title` | Identification. |
| `source` | `path`, `name`, `size`, `mtime`, `fingerprint`, `duration_s`, `audio_stream`, `codec`, `has_video`. |
| `settings.request` | The options of the command that made the transcript. |
| `settings.request_fingerprint` | Hash of the options that change content (for skipping). |
| `settings.language` | `language`, `source`, `probability`, `uncertain`, `windows` (per-window probabilities). |
| `settings.model` | `key`, `repo_id`, `revision`, `device`, `compute_type`, `beam_size`, `batch_size`. |
| `settings.glossary` | `terms` (used), `sources`, `dropped` (did not fit). |
| `settings.speakers` | `enabled`, `num_speakers`, `min_speakers`, `max_speakers`. |
| `stats` | `speech_s`, `processing_s`, `realtime_factor`, `units`, `models_used`, `fallbacks`. |
| `quality` | `counts` per flag, `flags` (segment id, start, end, reasons, excerpt), `removed`. |
| `speakers` | Labels in order of first appearance. |
| `segments[]` | `id`, `start`, `end` (seconds), `text`, `speaker`, `avg_logprob`, `no_speech_prob`, `compression_ratio`, `temperature`, `flags`, `unit`, and `words[]` (`start`, `end`, `text`, `probability`, `speaker`) with `--words` or `--speakers`. |
| `paragraphs[]` | `start`, `end`, `speaker`, `flags`, `segment_ids` (the Markdown is rendered from these). |
| `warnings` | Same warnings as in the receipt. |
| `outputs` | Markdown file name and its SHA-256 as written (detects manual edits). |

## Receipts (stdout)

Every command prints one JSON document with at least `ok`, `command`, `version` and `error`
(`null` or `{code, message, hint}`).

`transcribe` and `status` add:

| Field | Content |
|---|---|
| `job` | Job id (for `pytranscribe status JOB`). |
| `state` | `queued`, `running`, `done`, `failed` (job could not run), `interrupted` (worker died), `cancelled`. |
| `progress` | `stage`, `percent`, `eta_s`, `current_file`, `file_index`, `files_total`, `audio_done_s`, `audio_total_s`. |
| `summary` | Counts of `done`, `skipped`, `failed` recordings. |
| `results[]` | Per recording: `source`, `status`, `markdown`, `json`, `language`, `duration_s`, `flags`, `model`, `processing_s`, `error`, `warnings`. |
| `next` | The command to run while the job is still going; otherwise `null`. |
| `log` | Path of the job log. |

Other commands: `probe` adds `files[]` (streams, existing transcript, estimates) and `missing`;
`doctor` adds `checks[]` (`name`, `status` ok/warn/fail, `detail`, `hint`); `models` adds
`models[]`; `install-skill` adds `installed[]`; `status` without a job adds `jobs[]`.
