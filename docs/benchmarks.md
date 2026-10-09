# Benchmarks

Measurements on the target machine. They set the defaults in `model_catalog.py` (free GPU
memory needed per model, batch sizes) and `estimate.py` (speed). Re-run them after changing
models, drivers or library versions:

```bash
uv run python scripts/benchmark.py tests/data/cache/sv_baron_olson_07.mp3 --language sv --minutes 9
uv run python scripts/benchmark.py tests/data/cache/en_gift_of_the_magi.mp3 --language en --minutes 10
```

## Setup (2026-10-09)

- NVIDIA RTX A2000 Laptop GPU, 4 GB, driver 595.95. About 1.0–1.4 GB is held by desktop apps
  (Teams, browsers, VS Code, Outlook, ... render on the NVIDIA GPU), leaving 2.5–3.1 GB.
- Intel i7-11850H (8 cores), 32 GB RAM, Windows 11.
- faster-whisper 1.2.1, CTranslate2 4.8.2 (CUDA 12 libraries from pip), `int8_float16` on the
  GPU, `int8` on the CPU (8 threads).
- Audio: public-domain LibriVox readings (`tests/integration/test_real_models.py` has the URLs):
  9 minutes of Swedish ("Baron Olson och andra historier", chapter 7) and 10 minutes of English
  ("The Gift of the Magi").

**RTF** (real-time factor) = processing time / audio time, transcription only (model loading
excluded). 0.14 means 9 minutes of audio take 76 seconds (7x real time). **Peak GPU** is the
memory used above the level before loading. **Diff** is the word-level difference from the first
row of each table (the reference). It shows how much a setting changes the output, not
accuracy against a human transcript.

## Swedish (KB-Whisper), GPU

Reference: KB-Whisper large, beam 5, sequential.

| Model | Beam | Batch | Load s | RTF | Peak GPU GB | Diff |
|---|---|---|---|---|---|---|
| kb-large | 5 | 1 | 9.6 | 0.141 | 2.27 | 0 |
| kb-large | 1 | 1 | 8.3 | 0.116 | 2.21 | 0.5 % |
| kb-large | 5 | 4 | 8.5 | 0.205 | 2.65 | 2.0 % |
| kb-medium | 5 | 1 | 4.0 | 0.109 | 1.29 | 3.9 % |
| kb-medium | 1 | 1 | 4.3 | 0.088 | 1.16 | 3.9 % |
| kb-medium | 5 | 4 | 4.1 | 0.039 | 1.98 | 4.5 % |
| kb-medium | 5 | 8 | 3.9 | 0.036 | 2.69 | 4.4 % |

## Swedish (KB-Whisper medium), CPU

| Model | Beam | Batch | RTF | Diff from medium on GPU |
|---|---|---|---|---|
| kb-medium | 5 | 1 | 0.600 | 0.9 % |

## English (Whisper large-v3-turbo)

Reference: turbo on the GPU, beam 5, sequential.

| Device | Beam | Batch | Load s | RTF | Peak GPU GB | Diff |
|---|---|---|---|---|---|---|
| GPU | 5 | 1 | 5.7 | 0.047 | 1.27 | 0 |
| GPU | 5 | 8 | 4.6 | 0.024 | 2.15 | 6.2 % |
| CPU | 5 | 1 | 4.9 | 0.383 | – | 0.4 % |

## Decisions

- **KB-Whisper large is the Swedish default whenever 2.5 GB of GPU memory is free** (measured
  peak 2.27 GB plus a margin). It is barely slower than medium (RTF 0.141 vs 0.109) and visibly
  more accurate: on the same chapter, medium wrote "librevox.dorb", "i fria", "Jacksom" where
  large wrote "librevox.org", "är fria", "Jackson". If another program takes the memory during
  a job, the out-of-memory fallback switches to medium automatically.
- **Medium needs 1.5 GB, turbo 1.5 GB** (measured peaks 1.25–1.29 GB plus a margin).
- **Sequential decoding by default.** Batching gave KB-Whisper large no speed-up on this GPU
  (it ran slower, close to the memory limit). For medium it is about 3x faster, but its output
  drifts further from large (4.5 % vs 3.9 %). For English it changed 6 % of the words, so English
  stays sequential too.
- **`--quality fast` = KB-Whisper medium, batched x4, on the GPU** (RTF 0.039, 26x real time;
  needs about 2.2 GB). With less memory it falls back to medium with greedy decoding.
- **Estimates** (`estimate.py`, end-to-end including model loading): KB-Whisper large 0.17,
  medium 0.13, turbo 0.05 on the GPU; medium 0.6, turbo 0.4 on the CPU. Real runs replace these
  defaults over time (`history.jsonl`).

## What that means in practice

| 90-minute lecture | Time on this machine |
|---|---|
| Swedish, default (KB-Whisper large, GPU) | about 13–15 min |
| Swedish, KB-Whisper medium (GPU memory short) | about 10–12 min |
| Swedish, `--quality fast` | about 4 min |
| English (turbo, GPU) | about 5 min |
| Swedish on the CPU (medium) | about 55 min |
| English on the CPU | about 35 min |

Measured end to end (including loading, language detection and writing): a 6-minute Swedish
chapter took 70 s with large and 57 s with medium; a 13-minute English story took 52 s on the
GPU and 5 min 16 s on the CPU.

## A real lecture: glossary and strict style

A 71-minute Swedish engineering lecture (a private recording, not in the repository),
transcribed with KB-Whisper large on the GPU in about 8 minutes, with no passages flagged.
The lecturer's verdict: the overall meaning is right; some words and expressions are wrong
(for example "en lätt hämnd" for "ju lätt hänt"), mostly technical terms.

**Glossary.** A 22-term course glossary (`pytranscribe-glossary.txt`) fixed terms the model
heard as other words ("radiellt": 0 → 6 right, 4 → 1 wrong), but barely moved words it had
firmly learned another way ("lägesriktighet": 9 → 7 wrong). Worth using, not a cure-all.

**Strict style** (opt-in, both runs with the same glossary):

| | standard | strict |
|---|---|---|
| Words | 8,666 | 8,819 (+1.8 %) |
| "ju" / "liksom" | 157 / 5 | 171 / 8 |
| Six technical terms, right / wrong | 30 / 20 | 28 / 19 |
| Identical words | | 96 % |
| Time | 8 min 11 s | 8 min 20 s |

Strict keeps more spoken words and repetitions at about the same accuracy, so it stays opt-in.
