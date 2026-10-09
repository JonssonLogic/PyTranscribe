"""Language detection logic and automatic model choice."""

from __future__ import annotations

import numpy as np
import pytest

from pytranscribe.errors import EnvironmentProblem
from pytranscribe.language import aggregate, choose_windows, detect_language
from pytranscribe.model_catalog import (
    CATALOG,
    DeviceInfo,
    choose_model,
    cpu_fallback,
    fallback_after_oom,
)
from pytranscribe.vad import SpeechRegion


class TestWindows:
    def test_windows_spread_over_the_speech(self) -> None:
        speech = [SpeechRegion(0, 100), SpeechRegion(1000, 1100)]  # long silence in between
        windows = choose_windows(speech, 1200.0)
        assert len(windows) == 5
        # All windows sit in or next to speech, none in the middle of the silence.
        assert all(start < 115 or start > 985 for start, _ in windows)

    def test_short_audio_gives_one_window(self) -> None:
        windows = choose_windows([SpeechRegion(1, 8)], 10.0)
        assert windows == [(0.0, 10.0)]

    def test_no_speech(self) -> None:
        assert choose_windows([], 100.0) == []


class TestAggregate:
    def test_restricts_and_renormalises(self) -> None:
        language, probability, per_window = aggregate(
            [{"sv": 0.6, "no": 0.3, "en": 0.1}, {"sv": 0.2, "da": 0.7, "en": 0.1}]
        )
        assert language == "sv"
        assert per_window[0] == pytest.approx({"sv": 0.857142, "en": 0.142857}, rel=1e-4)
        assert probability == pytest.approx((0.6 / 0.7 + 0.2 / 0.3) / 2)

    def test_no_mass_on_candidates(self) -> None:
        assert aggregate([{"de": 1.0}]) == (None, None, [])


class TestDetectLanguage:
    def test_confident_english(self) -> None:
        audio = np.zeros(16000 * 200, dtype=np.float32)
        decision = detect_language(
            audio, [SpeechRegion(0, 200)], 200.0, lambda _: {"en": 0.95, "sv": 0.05}
        )
        assert decision.language == "en"
        assert decision.source == "detected"
        assert not decision.uncertain
        assert len(decision.windows) == 5

    def test_uncertain_result_is_marked(self) -> None:
        audio = np.zeros(16000 * 60, dtype=np.float32)
        decision = detect_language(
            audio, [SpeechRegion(0, 60)], 60.0, lambda _: {"sv": 0.55, "en": 0.45}
        )
        assert decision.language == "sv" and decision.uncertain

    def test_no_speech(self) -> None:
        decision = detect_language(np.zeros(16000, dtype=np.float32), [], 1.0, lambda _: {})
        assert (decision.language, decision.source) == (None, "none")


GPU = DeviceInfo(cuda_available=True, free_vram_gb=3.5)
SMALL_GPU = DeviceInfo(cuda_available=True, free_vram_gb=2.0)
NO_GPU = DeviceInfo(cuda_available=False)


class TestChooseModel:
    def test_english_uses_turbo_on_the_gpu(self) -> None:
        choice = choose_model("en", "standard", "auto", "auto", GPU)
        assert (choice.spec.key, choice.device, choice.compute_type) == (
            "turbo",
            "cuda",
            "int8_float16",
        )

    @pytest.mark.parametrize(
        ("device_info", "expected"),
        [
            (GPU, ("kb-large", "cuda")),
            (SMALL_GPU, ("kb-medium", "cuda")),
            (NO_GPU, ("kb-medium", "cpu")),
        ],
    )
    def test_swedish_auto_picks_the_best_that_fits(
        self, device_info: DeviceInfo, expected: tuple
    ) -> None:
        choice = choose_model("sv", "standard", "auto", "auto", device_info)
        assert (choice.spec.key, choice.device) == expected

    def test_quality_and_style(self) -> None:
        assert choose_model("sv", "standard", "best", "auto", NO_GPU).spec.key == "kb-large"
        assert choose_model("sv", "strict", "auto", "auto", GPU).spec.key == "kb-large-strict"

    def test_fast_is_batched_medium_when_memory_allows(self) -> None:
        fast = choose_model("sv", "standard", "fast", "auto", GPU)
        assert (fast.spec.key, fast.device, fast.beam_size, fast.batch_size) == (
            "kb-medium",
            "cuda",
            5,
            4,
        )
        tight = choose_model("sv", "standard", "fast", "auto", SMALL_GPU)
        assert (tight.spec.key, tight.beam_size, tight.batch_size) == ("kb-medium", 1, 1)
        assert choose_model("en", "standard", "fast", "auto", GPU).beam_size == 1

    def test_large_needs_its_measured_memory(self) -> None:
        assert (
            choose_model("sv", "standard", "auto", "auto", DeviceInfo(True, 2.6)).spec.key
            == "kb-large"
        )
        assert (
            choose_model("sv", "standard", "auto", "auto", DeviceInfo(True, 2.4)).spec.key
            == "kb-medium"
        )

    def test_device_cpu_is_respected(self) -> None:
        assert choose_model("sv", "standard", "auto", "cpu", GPU).device == "cpu"

    def test_device_cuda_without_gpu_is_an_error(self) -> None:
        with pytest.raises(EnvironmentProblem) as error:
            choose_model("sv", "standard", "auto", "cuda", NO_GPU)
        assert error.value.code == "cuda_unavailable"


class TestFallbacks:
    def test_out_of_memory_chain(self) -> None:
        large = choose_model("sv", "standard", "auto", "auto", GPU)
        medium = fallback_after_oom(large)
        assert medium is not None and (medium.spec.key, medium.device) == ("kb-medium", "cuda")
        cpu = fallback_after_oom(medium)
        assert cpu is not None and (cpu.spec.key, cpu.device, cpu.compute_type) == (
            "kb-medium",
            "cpu",
            "int8",
        )
        assert fallback_after_oom(cpu) is None

    def test_strict_falls_back_to_the_cpu(self) -> None:
        strict = choose_model("sv", "strict", "auto", "auto", GPU)
        cpu = fallback_after_oom(strict)
        assert cpu is not None and (cpu.spec.key, cpu.device) == ("kb-large-strict", "cpu")
        assert cpu_fallback(strict, "auto").spec.key == "kb-large-strict"

    def test_gpu_failure_goes_to_the_cpu(self) -> None:
        large = choose_model("sv", "standard", "auto", "auto", GPU)
        assert cpu_fallback(large, "auto").spec.key == "kb-medium"
        assert cpu_fallback(large, "best").spec.key == "kb-large"

    def test_catalog_keys_match(self) -> None:
        assert all(key == spec.key for key, spec in CATALOG.items())
        # Standard style lives on the default branch; the "standard" tag has no CTranslate2 weights.
        assert CATALOG["kb-large"].revision is None and not CATALOG["kb-large"].convert
        # The strict tag's CTranslate2 file is the standard one: strict is converted locally.
        assert (
            CATALOG["kb-large-strict"].revision == "strict" and CATALOG["kb-large-strict"].convert
        )
        assert "kb-medium-strict" not in CATALOG


class TestStrictStyle:
    def test_strict_uses_the_large_strict_model(self) -> None:
        choice = choose_model("sv", "strict", "auto", "auto", GPU)
        assert (choice.spec.key, choice.device, choice.beam_size) == ("kb-large-strict", "cuda", 5)

    def test_strict_on_a_short_gpu_runs_on_the_cpu(self) -> None:
        choice = choose_model("sv", "strict", "auto", "auto", SMALL_GPU)
        assert (choice.spec.key, choice.device) == ("kb-large-strict", "cpu")

    def test_strict_fast_is_greedy(self) -> None:
        assert choose_model("sv", "strict", "fast", "auto", GPU).beam_size == 1

    def test_strict_does_not_affect_english(self) -> None:
        assert choose_model("en", "strict", "auto", "auto", GPU).spec.key == "turbo"
