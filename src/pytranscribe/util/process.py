"""Process helpers: liveness checks and starting detached background workers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def process_alive(pid: int | None) -> bool:
    """Return True if a process with this id is still running."""
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        return _windows_process_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Exists, but belongs to another user.
    return True


def _windows_process_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        # Access denied means the process exists but we may not inspect it.
        return bool(ctypes.get_last_error() == error_access_denied)
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def spawn_detached(args: list[str], *, log_path: Path, env: dict[str, str] | None = None) -> int:
    """Start ``args`` as a background process that outlives the calling shell.

    The child gets no console and no stdin; its stdout and stderr are appended to
    ``log_path``. On Windows the child also tries to break away from the caller's job
    object, so an agent closing its shell does not kill the worker; if the caller's job
    object forbids that, the child is started without breakaway.

    Returns:
        The child's process id.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        common: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log,
            "stderr": log,
            "close_fds": True,
            "env": env,
        }
        if sys.platform == "win32":
            base_flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            try:
                process = subprocess.Popen(  # type: ignore[call-overload]
                    args, creationflags=base_flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **common
                )
            except OSError:
                process = subprocess.Popen(args, creationflags=base_flags, **common)  # type: ignore[call-overload]
        else:
            process = subprocess.Popen(args, start_new_session=True, **common)  # type: ignore[call-overload]
    return int(process.pid)
