"""A cross-platform, non-blocking exclusive file lock.

The operating system releases the lock when the holding process exits, even after a crash,
so a dead job can never block the queue forever.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import TracebackType
from typing import IO


class ExclusiveLock:
    """Exclusive lock on a file, acquired without blocking.

    Example::

        lock = ExclusiveLock(path)
        if lock.try_acquire():
            try:
                ...  # we own the GPU
            finally:
                lock.release()
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: IO[bytes] | None = None

    @property
    def held(self) -> bool:
        """True while this object holds the lock."""
        return self._handle is not None

    def try_acquire(self) -> bool:
        """Take the lock if it is free. Returns False immediately if someone else has it."""
        if self._handle is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")  # noqa: SIM115 - kept open while the lock is held
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        """Release the lock if held. Safe to call more than once."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass  # Closing the handle below releases it anyway.
        finally:
            handle.close()

    def __enter__(self) -> ExclusiveLock:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()
