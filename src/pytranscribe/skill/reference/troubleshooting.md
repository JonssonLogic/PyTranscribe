# PyTranscribe troubleshooting

Start with `pytranscribe doctor`. Each warning or failure comes with a hint. `doctor --deep` also
runs a model on the GPU.

| Symptom / error code | Cause and fix |
|---|---|
| `ffmpeg_missing`, `ffprobe_missing` | ffmpeg is not installed or not on PATH. The user installs it (`winget install Gyan.FFmpeg`) and opens a new terminal. |
| `not_found` | Wrong path. Quote paths with spaces; use forward slashes or escaped backslashes. |
| `no_audio`, `unreadable_media`, `decode_failed` | The file has no sound or is damaged/incomplete. Check it plays in a media player. |
| `transcript_edited` | The user changed the transcript after it was written. Ask before re-running with `--force`, which overwrites their edits. |
| `output_collision` | Two recordings with the same name (`lecture.mp4`, `lecture.m4a`) would write the same transcript. Transcribe one of them with `--out DIR`. |
| Slow, `device: cpu` in the front matter | No usable GPU, or not enough free GPU memory. Run `doctor`: `gpu_memory` and `cuda_libraries` explain why. Closing GPU-heavy programs (browsers, video tools) frees memory. |
| `model: KBLab/kb-whisper-medium` instead of large | Not enough free GPU memory for large when the job started. Medium is somewhat less accurate. Free GPU memory and re-run with `--force`, or use `--quality best` (may run on the CPU, slowly). |
| `gpu_failed`, `cuda_unavailable` | The GPU could not be used. Without `--device cuda` the tool falls back to the CPU automatically. |
| `model_missing` | The model is not installed. Transcription never downloads (it runs offline). The user runs `pytranscribe models download` (or `models download NAME`) once, while online. For `--style strict` (opt-in) the hint also names the `strict` install extra. |
| `strict_not_installed` | `models download kb-large-strict` needs the optional `strict` packages to convert the model. The user reinstalls with the extra, as the hint says. |
| `download_failed` | No internet connection, or Hugging Face is unavailable. Retry later. |
| `speakers_not_installed` | The optional speaker-label packages are missing. The user reinstalls with the `speakers` extra (see README). |
| `speakers_model_missing`, `speakers_token_missing`, `speakers_model_unavailable` | One-time setup for speaker labels: the user accepts the conditions at https://huggingface.co/pyannote/speaker-diarization-community-1, runs `uvx --from huggingface-hub hf auth login`, then `pytranscribe models download speakers`. After that it works offline. Do not handle tokens yourself. |
| `worker_stopped` (state `interrupted`) | The background process died (reboot, crash, killed). Run the same `transcribe` command again; finished parts are reused. The job log path is in the hint. |
| Exit code 10 forever | The job is queued behind another job (one GPU), or a long recording is still running. `progress.stage` says which; `pytranscribe status` lists all jobs. |
| Wrong language | Re-run with `--language sv` or `--language en` and `--force`. |
| Many ⚠ passages | Poor audio: distant microphone, music, cross-talk. Quote those passages with care. A glossary helps with names and terms. |
| Repeated or invented sentences | Typical Whisper failure on silence or noise; most are flagged ⚠ (`repetition`, `possible hallucination`). |

## Stopping a job

`pytranscribe status JOB` shows the job's state. A background job runs in its own process; to stop
it, end that process (its id is in the job folder's `worker.json`, below
`%LOCALAPPDATA%\pytranscribe\jobs\<job>`). Running the command again later resumes it.

## Where things are

- Job status and logs: `%LOCALAPPDATA%\pytranscribe\jobs\<job id>\` (`status.json`, `log.txt`).
- Work files for resuming: `%LOCALAPPDATA%\pytranscribe\work\` (deleted when a transcript is done).
- Models: the Hugging Face cache, `%USERPROFILE%\.cache\huggingface\hub`.
