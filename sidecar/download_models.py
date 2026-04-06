"""
Download all models at Docker build time so the image is self-contained.

For the intent model, this script first tries to download a pre-converted
ONNX model from the onnxruntime HuggingFace org.  If that fails, it falls
back to pulling the original HuggingFace model and converting it to ONNX
INT4 with Olive auto-opt.

Run: python download_models.py --models-dir /models
"""

import argparse
import subprocess
import sys
from pathlib import Path

import onnx_asr

DEFAULT_MODELS_DIR = "/models"
DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
# Pre-converted ONNX repo on HuggingFace
DEFAULT_INTENT_ONNX_REPO = "onnx-community/Qwen2.5-0.5B-Instruct"
DEFAULT_INTENT_ONNX_SUBDIR = ""
# Fallback: original HuggingFace model for olive conversion
DEFAULT_INTENT_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DEVICE = "cpu"
DEFAULT_PROVIDER = "CPUExecutionProvider"


def convert_with_olive(
    hf_model: str, target: Path, device: str, provider: str
) -> None:
    """Convert a HuggingFace model to optimised ONNX INT4 using Olive auto-opt."""
    print(f"[download] Converting {hf_model} with olive auto-opt ({device}/{provider}) …")
    cmd = [
        sys.executable, "-m", "olive", "auto-opt",
        "--model_name_or_path", hf_model,
        "--output_path", str(target),
        "--device", device,
        "--provider", provider,
        "--precision", "int4",
        "--use_model_builder",
        "--log_level", "1",
    ]
    subprocess.run(cmd, check=True)
    print("[download] Olive conversion done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download StagIAire models")
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--stt-model", type=str, default=DEFAULT_STT_MODEL)
    parser.add_argument(
        "--intent-onnx-repo", type=str, default=DEFAULT_INTENT_ONNX_REPO,
        help="HuggingFace repo with pre-converted ONNX model",
    )
    parser.add_argument(
        "--intent-onnx-subdir", type=str, default=DEFAULT_INTENT_ONNX_SUBDIR,
        help="Subdirectory inside the ONNX repo containing the model",
    )
    parser.add_argument(
        "--intent-hf-model", type=str, default=DEFAULT_INTENT_HF_MODEL,
        help="Original HuggingFace model ID (fallback for olive conversion)",
    )
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER)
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

    # Intent — try pre-converted ONNX, fallback to olive conversion
    intent_target = models_dir / "intent-model"
    if not intent_target.exists():
        convert_with_olive(
            args.intent_hf_model, intent_target, args.device, args.provider
        )
    else:
        print(f"[download] Intent model already present at {intent_target}")

    # Verify the model directory looks valid
    onnx_files = list(intent_target.rglob("*.onnx"))
    if not onnx_files:
        raise RuntimeError(
            f"No .onnx files found in {intent_target}. "
            "Model download or conversion may have failed."
        )
    print(f"[download] Intent model ready at {intent_target} ({len(onnx_files)} .onnx file(s))")

    print("[download] All models ready.")


if __name__ == "__main__":
    main()
