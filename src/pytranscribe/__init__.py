"""PyTranscribe: local, agent-first transcription of Swedish and English recordings.

Audio and video files become Markdown transcripts (plus a JSON companion with extra
detail). Swedish is transcribed with KB-Whisper from the National Library of Sweden,
English with OpenAI Whisper large-v3-turbo; everything runs on the local machine.

Where to start reading:

* ``SPEC.md`` - what the tool does and why.
* ``docs/developer-guide.md`` - architecture, module map and how to extend it.
* :mod:`pytranscribe.pipeline` - the per-recording processing steps.
* :mod:`pytranscribe.cli.main` - the command-line entry point.
"""

__version__ = "0.1.0"
