"""
Speech-to-Text engine using onnx-asr with Parakeet TDT v3 (multilingual).

Wraps onnx-asr.load_model to provide a simple transcribe(pcm, sample_rate) API.
"""

import onnx_asr
import numpy as np
import numpy.typing as npt


class SttEngine:
    """Speech-to-text powered by onnx-asr."""

    def __init__(self, model_name: str) -> None:
        # load_model downloads from HuggingFace on first use,
        # then caches in models_dir.
        self._model = onnx_asr.load_model(
            model_name
        )

    def transcribe(
        self,
        pcm: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> str:
        """Transcribe a float32 PCM waveform and return the text."""
        result = self._model.recognize(pcm, sample_rate=sample_rate)
        # recognize() returns a string for single input
        if isinstance(result, str):
            return result.strip()
        # In case it returns a TimestampedResult
        return str(result.text).strip() if hasattr(result, "text") else str(result).strip()
