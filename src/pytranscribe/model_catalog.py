"""The models the tool can use, and how one is chosen for a recording (SPEC.md 3.1-3.2).

To add a model, add a :class:`ModelSpec` to :data:`CATALOG` and, if it should be picked
automatically, extend :func:`choose_model`. The GPU memory figures were measured on the
target machine with ``scripts/benchmark.py`` (see ``docs/benchmarks.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from pytranscribe.errors import EnvironmentProblem


@dataclass(frozen=True)
class ModelSpec:
    """A downloadable model.

    Attributes:
        key: Short stable name used on the command line (``models download kb-large``).
        repo_id: Hugging Face repository.
        revision: Git tag or branch, or None for the default branch.
        kind: ``"whisper"`` (CTranslate2 model for faster-whisper) or ``"diarization"``.
        languages: Languages the model is used for.
        download_gb: Approximate download size.
        vram_gb: Free GPU memory needed to run it with ``int8_float16`` (benchmarked).
        description: One line for ``models list``.
        convert: The Hub has no usable CTranslate2 file for this revision, so
            ``models download`` converts the original (transformers) weights locally into
            ``<app home>/models/<key>`` (needs the ``strict`` extra). Such models are opt-in.
    """

    key: str
    repo_id: str
    revision: str | None
    kind: str
    languages: tuple[str, ...]
    download_gb: float
    vram_gb: float
    description: str
    convert: bool = False


CATALOG: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            key="kb-large",
            repo_id="KBLab/kb-whisper-large",
            # The default branch is the "standard" style. Its "standard" tag points to an
            # older commit without the CTranslate2 weights (model.bin), so it is not used.
            revision=None,
            kind="whisper",
            languages=("sv",),
            download_gb=3.1,
            vram_gb=2.5,  # measured peak 2.27 GB + margin
            description="KB-Whisper large, Swedish, 'standard' style (default for Swedish)",
        ),
        ModelSpec(
            key="kb-large-strict",
            repo_id="KBLab/kb-whisper-large",
            # KBLab's "strict" tag only has the strict weights as model.safetensors; its
            # CTranslate2 model.bin is a copy of the standard one. So the strict weights are
            # converted locally, and the style is opt-in (``--style strict``).
            revision="strict",
            kind="whisper",
            languages=("sv",),
            download_gb=3.2,
            vram_gb=2.5,  # same architecture as kb-large
            description="KB-Whisper large, Swedish, 'strict' (verbatim) style; opt-in, converted locally",
            convert=True,
        ),
        ModelSpec(
            key="kb-medium",
            repo_id="KBLab/kb-whisper-medium",
            revision=None,  # default branch = "standard" style (see kb-large)
            kind="whisper",
            languages=("sv",),
            download_gb=1.5,
            vram_gb=1.5,  # measured peak 1.25-1.27 GB + margin
            description="KB-Whisper medium, Swedish, used when GPU memory is short",
        ),
        ModelSpec(
            key="turbo",
            repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            revision=None,
            kind="whisper",
            languages=("en",),
            download_gb=1.6,
            vram_gb=1.5,  # measured peak 1.25-1.27 GB + margin
            description="OpenAI Whisper large-v3-turbo: English, and language detection",
        ),
        ModelSpec(
            key="speakers",
            repo_id="pyannote/speaker-diarization-community-1",
            revision=None,
            kind="diarization",
            languages=(),
            download_gb=0.05,
            vram_gb=0.0,
            description="pyannote speaker labelling (optional; gated, needs a Hugging Face token)",
        ),
    )
}

#: Downloaded by ``pytranscribe models download`` without arguments.
DEFAULT_DOWNLOADS = ("kb-large", "kb-medium", "turbo")
#: Model used for language detection (it is multilingual; KB-Whisper is not).
DETECTION_MODEL = "turbo"


@dataclass(frozen=True)
class DeviceInfo:
    """What the machine offers right now."""

    cuda_available: bool
    free_vram_gb: float | None = None
    gpu_name: str | None = None


@dataclass(frozen=True)
class ModelChoice:
    """A model plus the settings to run it with.

    Attributes:
        spec: The model.
        device: ``"cuda"`` or ``"cpu"``.
        compute_type: CTranslate2 compute type (``int8_float16`` on GPU, ``int8`` on CPU).
        beam_size: Beam search width (1 = greedy).
        batch_size: Batched-inference width; 1 = sequential decoding with temperature fallback.
        reason: Why this choice was made, for logs and the JSON.
    """

    spec: ModelSpec
    device: str
    compute_type: str
    beam_size: int
    batch_size: int
    reason: str


#: Decoding settings, decided by the benchmark (docs/benchmarks.md). Sequential decoding is the
#: default: it is the most accurate, and batching gave KB-Whisper large no speed-up on a 4 GB GPU.
_GPU_BATCH_SIZE = 1
_CPU_BATCH_SIZE = 1
#: ``--quality fast`` on the GPU: KB-Whisper medium, batched (26x real time, 1.98 GB peak).
_FAST_GPU_BATCH_SIZE = 4
_FAST_GPU_VRAM_GB = 2.2


def choose_model(
    language: str, style: str, quality: str, device: str, info: DeviceInfo
) -> ModelChoice:
    """Choose the model and settings for one recording.

    Args:
        language: ``"sv"`` or ``"en"``.
        style: ``"standard"`` or ``"strict"`` (Swedish only).
        quality: ``"auto"``, ``"best"`` or ``"fast"``.
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        info: Current GPU state.

    Raises:
        EnvironmentProblem: ``device="cuda"`` was requested but no usable GPU exists.
    """
    if device == "cuda" and not info.cuda_available:
        raise EnvironmentProblem(
            "cuda_unavailable",
            "--device cuda was requested, but no usable NVIDIA GPU was found.",
            hint="Run `pytranscribe doctor` to see why, or use --device auto.",
        )
    use_gpu_if_fits = device in ("auto", "cuda") and info.cuda_available

    if language == "en":
        beam = 1 if quality == "fast" else 5
        return _place(CATALOG["turbo"], use_gpu_if_fits, info, beam, "English uses Whisper turbo")

    if style == "strict":
        # Opt-in verbatim style: there is one strict model; on a short GPU it runs on the CPU.
        beam = 1 if quality == "fast" else 5
        strict = CATALOG["kb-large-strict"]
        return _place(
            strict, use_gpu_if_fits, info, beam, "--style strict uses KB-Whisper large (strict)"
        )

    large, medium = CATALOG["kb-large"], CATALOG["kb-medium"]

    if quality == "fast":
        if use_gpu_if_fits and _has_free(info, _FAST_GPU_VRAM_GB):
            return _gpu(
                medium, 5, "--quality fast: KB-Whisper medium, batched", _FAST_GPU_BATCH_SIZE
            )
        return _place(medium, use_gpu_if_fits, info, 1, "--quality fast: KB-Whisper medium, greedy")
    if quality == "best":
        return _place(large, use_gpu_if_fits, info, 5, "--quality best uses KB-Whisper large")
    # auto: the best model that fits in free GPU memory; medium on the CPU.
    if use_gpu_if_fits and _fits(large, info):
        return _gpu(large, 5, "KB-Whisper large fits in free GPU memory")
    if use_gpu_if_fits and _fits(medium, info):
        return _gpu(medium, 5, "Not enough free GPU memory for large; using medium")
    return _cpu(medium, 5, "No GPU with enough free memory; using medium on the CPU")


def fallback_after_oom(choice: ModelChoice) -> ModelChoice | None:
    """The next smaller option after the GPU ran out of memory, or None if there is none.

    KB-Whisper large falls back to medium on the GPU; anything else on the GPU (including the
    strict model, which has no smaller version) falls back to the CPU.
    """
    if choice.device != "cuda":
        return None
    if choice.spec.key == "kb-large":
        return replace(
            choice, spec=CATALOG["kb-medium"], reason="GPU out of memory; switched to medium"
        )
    return replace(
        choice,
        device="cpu",
        compute_type="int8",
        batch_size=_CPU_BATCH_SIZE,
        reason="GPU out of memory; switched to the CPU",
    )


def cpu_fallback(choice: ModelChoice, quality: str) -> ModelChoice:
    """The CPU alternative when the GPU cannot be used at all (driver or library trouble).

    KB-Whisper large is too slow on a laptop CPU, so it becomes medium unless
    ``--quality best`` was asked for. The strict model stays (it has no smaller version).
    """
    spec = choice.spec
    if spec.key == "kb-large" and quality != "best":
        spec = CATALOG["kb-medium"]
    return ModelChoice(
        spec, "cpu", "int8", choice.beam_size, _CPU_BATCH_SIZE, "GPU unusable; running on the CPU"
    )


def _fits(spec: ModelSpec, info: DeviceInfo) -> bool:
    return _has_free(info, spec.vram_gb)


def _has_free(info: DeviceInfo, gigabytes: float) -> bool:
    # Unknown free memory (no NVML): try the GPU and rely on the out-of-memory fallback.
    return info.free_vram_gb is None or info.free_vram_gb >= gigabytes


def _place(spec: ModelSpec, use_gpu: bool, info: DeviceInfo, beam: int, reason: str) -> ModelChoice:
    if use_gpu and _fits(spec, info):
        return _gpu(spec, beam, reason)
    if use_gpu:
        reason += " (not enough free GPU memory; running on the CPU)"
    return _cpu(spec, beam, reason)


def _gpu(spec: ModelSpec, beam: int, reason: str, batch: int = _GPU_BATCH_SIZE) -> ModelChoice:
    return ModelChoice(spec, "cuda", "int8_float16", beam, batch, reason)


def _cpu(spec: ModelSpec, beam: int, reason: str) -> ModelChoice:
    return ModelChoice(spec, "cpu", "int8", beam, _CPU_BATCH_SIZE, reason)
