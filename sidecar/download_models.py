"""
Download all models at Docker build time so the image is self-contained.

- VAD + STT: downloaded via onnx-asr (silero + parakeet).
- Intent: downloads multilingual MiniLM NLI model and exports to ONNX.

Run: python download_models.py --models-dir /models
"""

import argparse
from pathlib import Path

import onnx_asr
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

DEFAULT_MODELS_DIR = "/models"
DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
DEFAULT_INTENT_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download StagIAire models")
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--stt-model", type=str, default=DEFAULT_STT_MODEL)
    parser.add_argument("--intent-model", type=str, default=DEFAULT_INTENT_MODEL)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # VAD — silero-vad (downloaded by onnx-asr on first load)
    print("[download] VAD: silero-vad …")
    onnx_asr.load_vad("silero")
    print("[download] VAD: done")

    # STT — onnx-asr downloads on first load_model call
    print(f"[download] STT: {args.stt_model} …")
    onnx_asr.load_model(args.stt_model)
    print("[download] STT: done")

    # Intent — download and export multilingual NLI model to ONNX
    intent_target = models_dir / "intent-nli"
    if not intent_target.exists():
        print(f"[download] Intent: {args.intent_model} → ONNX …")
        model = ORTModelForSequenceClassification.from_pretrained(
            args.intent_model,
            export=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.intent_model)
        model.save_pretrained(str(intent_target))
        tokenizer.save_pretrained(str(intent_target))
        print(f"[download] Intent: done ({intent_target})")
    else:
        print(f"[download] Intent model already present at {intent_target}")

    print("[download] All models ready.")


if __name__ == "__main__":
    main()
