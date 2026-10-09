"""Speech-recognition engines and the manager that keeps at most one model loaded.

The target GPU has 4 GB of memory, room for one model at a time, so :class:`EngineManager`
unloads the current model before loading another. Within a batch of recordings in the same
language the model simply stays loaded.
"""

from __future__ import annotations

import gc
import logging

from pytranscribe.engine.base import (
    DecodeOptions,
    Engine,
    EngineFactory,
    GpuFailure,
    GpuOutOfMemory,
    is_out_of_memory,
)
from pytranscribe.model_catalog import ModelChoice

__all__ = [
    "DecodeOptions",
    "Engine",
    "EngineFactory",
    "EngineManager",
    "GpuFailure",
    "GpuOutOfMemory",
    "default_engine_factory",
    "is_out_of_memory",
]

log = logging.getLogger(__name__)


def default_engine_factory(choice: ModelChoice) -> Engine:
    """Create the production engine (faster-whisper). Imported lazily: it loads CUDA."""
    from pytranscribe.engine.faster_whisper_engine import FasterWhisperEngine

    return FasterWhisperEngine(choice)


class EngineManager:
    """Loads engines on demand and keeps only the most recent one in memory."""

    def __init__(self, factory: EngineFactory = default_engine_factory) -> None:
        self._factory = factory
        self._current: Engine | None = None

    @property
    def current(self) -> Engine | None:
        """The loaded engine, if any."""
        return self._current

    def get(self, choice: ModelChoice) -> Engine:
        """Return an engine for ``choice``, loading it (and unloading another) if needed."""
        if self._current is not None and self._current.choice == choice:
            return self._current
        self.close()
        log.info("Loading %s on %s (%s)", choice.spec.repo_id, choice.device, choice.compute_type)
        self._current = self._factory(choice)
        return self._current

    def close(self) -> None:
        """Unload the current engine and return its memory."""
        if self._current is not None:
            self._current.close()
            self._current = None
            gc.collect()
