"""GPU support: CUDA libraries on Windows and free-memory queries.

CTranslate2 (the engine under faster-whisper) needs NVIDIA's cuBLAS and cuDNN libraries.
They are installed as pip wheels (``nvidia-cublas-cu12``, ``nvidia-cudnn-cu12``) into
``site-packages/nvidia/<library>/bin``, a folder Windows does not search for DLLs.
:func:`setup_cuda_dll_paths` adds those folders; it must run before ``ctranslate2`` is
imported, which :mod:`pytranscribe.engine.faster_whisper_engine` takes care of.

Free GPU memory is read through NVML (installed with the NVIDIA driver) and drives the
automatic model choice. Memory figures are in GiB (1024³ bytes), shown as "GB".
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pytranscribe.model_catalog import DeviceInfo

_GIB = 1024**3
_added_dll_dirs: list[str] | None = None

#: DLLs CTranslate2 loads for Whisper on the GPU (Windows names).
REQUIRED_WINDOWS_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")


def nvidia_library_dirs() -> list[Path]:
    """Folders with NVIDIA runtime libraries installed by the ``nvidia-*`` pip wheels."""
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return []
    found = []
    for root in spec.submodule_search_locations:
        for library in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            for sub in ("bin", "lib"):
                candidate = Path(root) / library / sub
                if candidate.is_dir():
                    found.append(candidate)
    return found


def setup_cuda_dll_paths() -> list[str]:
    """Make the pip-installed CUDA libraries loadable on Windows (idempotent).

    Adds each ``nvidia/*/bin`` folder to the DLL search path and to ``PATH`` (CTranslate2
    loads cuDNN lazily with the default search order, which uses ``PATH``).

    Returns:
        The folders added (empty on other platforms or when the wheels are missing).
    """
    global _added_dll_dirs
    if _added_dll_dirs is not None:
        return _added_dll_dirs
    added: list[str] = []
    if sys.platform == "win32":
        for directory in nvidia_library_dirs():
            if directory.name == "bin":
                os.add_dll_directory(str(directory))
                added.append(str(directory))
        if added:
            os.environ["PATH"] = os.pathsep.join([*added, os.environ.get("PATH", "")])
    _added_dll_dirs = added
    return added


@dataclass(frozen=True)
class GpuStatus:
    """The first NVIDIA GPU as seen by the driver."""

    available: bool
    name: str | None = None
    total_gb: float | None = None
    free_gb: float | None = None
    driver: str | None = None
    error: str | None = None


def query_gpu() -> GpuStatus:
    """Read GPU name and memory through NVML, falling back to ``nvidia-smi``."""
    try:
        return _query_nvml()
    except Exception as nvml_error:  # NVML missing or failing: try the command-line tool.
        status = _query_nvidia_smi()
        if status.available or status.error:
            return status
        return GpuStatus(False, error=f"NVML: {nvml_error}")


def device_info() -> DeviceInfo:
    """Current GPU state in the form :func:`pytranscribe.model_catalog.choose_model` uses."""
    status = query_gpu()
    return DeviceInfo(
        cuda_available=status.available, free_vram_gb=status.free_gb, gpu_name=status.name
    )


@dataclass(frozen=True)
class CudaCheck:
    """Result of :func:`check_cuda_libraries`."""

    ok: bool
    detail: str
    compute_types: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


def check_cuda_libraries() -> CudaCheck:
    """Verify that CTranslate2 can use the GPU: device visible and libraries loadable.

    cuBLAS and cuDNN are loaded lazily by CTranslate2, so they are loaded explicitly here
    to prove they exist before a long job finds out the hard way.
    """
    setup_cuda_dll_paths()
    try:
        import ctranslate2
    except ImportError as error:
        return CudaCheck(False, f"ctranslate2 cannot be imported: {error}")
    try:
        count = ctranslate2.get_cuda_device_count()
    except Exception as error:
        return CudaCheck(False, f"CTranslate2 cannot query CUDA: {error}")
    if count == 0:
        return CudaCheck(False, "CTranslate2 sees no CUDA device.")
    missing: list[str] = []
    if sys.platform == "win32":
        import ctypes

        for name in REQUIRED_WINDOWS_DLLS:
            try:
                ctypes.WinDLL(name)
            except OSError:
                missing.append(name)
    try:
        compute_types = tuple(sorted(ctranslate2.get_supported_compute_types("cuda")))
    except Exception:
        compute_types = ()
    if missing:
        return CudaCheck(
            False, "CUDA libraries not found: " + ", ".join(missing), compute_types, tuple(missing)
        )
    return CudaCheck(True, f"{count} CUDA device(s); libraries load", compute_types)


def _query_nvml() -> GpuStatus:
    import pynvml

    pynvml.nvmlInit()
    try:
        if pynvml.nvmlDeviceGetCount() == 0:
            return GpuStatus(False, error="No NVIDIA GPU found.")
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        driver = pynvml.nvmlSystemGetDriverVersion()
        return GpuStatus(
            available=True,
            name=name.decode() if isinstance(name, bytes) else str(name),
            total_gb=round(memory.total / _GIB, 2),
            free_gb=round(memory.free / _GIB, 2),
            driver=driver.decode() if isinstance(driver, bytes) else str(driver),
        )
    finally:
        pynvml.nvmlShutdown()


def _query_nvidia_smi() -> GpuStatus:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return GpuStatus(False)
    try:
        output = subprocess.run(
            [executable, "--query-gpu=name,memory.total,memory.free,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout  # fmt: skip
        name, total, free, driver = (part.strip() for part in output.splitlines()[0].split(","))
        return GpuStatus(
            True, name, round(float(total) / 1024, 2), round(float(free) / 1024, 2), driver
        )
    except Exception as error:
        return GpuStatus(False, error=f"nvidia-smi: {error}")
