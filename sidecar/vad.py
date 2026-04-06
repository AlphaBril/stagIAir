"""
Voice Activity Detection using silero-vad via onnx-asr.

Used to detect whether an audio chunk contains speech before
running the (heavier) STT + intent pipeline.
"""

import onnx_asr
import numpy as np
import numpy.typing as npt


class VadEngine:
    """Thin wrapper around onnx-asr silero VAD."""

    def __init__(self) -> None:
        self._vad = onnx_asr.load_vad("silero")

    def has_speech(
        self,
        pcm: npt.NDArray[np.float32],
        sample_rate: int,
        threshold: float = 0.5,
        min_speech_ms: float = 250,
    ) -> bool:
        """Return True if the audio chunk contains speech."""
        # silero-vad works on 16 kHz mono — resample if needed
        # onnx-asr handles resampling internally when used with a model,
        # but for standalone VAD we feed it directly.
        # The VAD segment_batch API expects batched input.
        waveform = pcm.reshape(1, -1)
        waveform_len = np.array([pcm.shape[0]], dtype=np.int64)

        sr = 16_000 if sample_rate >= 12_000 else 8_000
        segments = self._vad.segment_batch(
            waveform,
            waveform_len,
            sr,
            min_speech_duration_ms=min_speech_ms,
        )

        # Check if any speech segment was found
        for batch in segments:
            for _start, _end in batch:
                return True

        return False
