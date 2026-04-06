"""
Download all models at Docker build time so the image is self-contained.

- VAD + STT: downloaded via onnx-asr (silero + parakeet).
- Intent: downloads a pre-quantised GGUF (Q5_K_M) from HuggingFace.

Run: python download_models.py --models-dir /models
"""

import argparse
from pathlib import Path

import onnx_asr
from huggingface_hub import hf_hub_download

DEFAULT_MODELS_DIR = "/models"
DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
# Pre-quantised GGUF on HuggingFace
DEFAULT_INTENT_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
DEFAULT_INTENT_FILE = "qwen2.5-0.5b-instruct-q5_k_m.gguf"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download StagIAire models")
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--stt-model", type=str, default=DEFAULT_STT_MODEL)
    parser.add_argument("--intent-repo", type=str, default=DEFAULT_INTENT_REPO)
    parser.add_argument("--intent-file", type=str, default=DEFAULT_INTENT_FILE)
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

    # Intent — download GGUF from HuggingFace Hub
    intent_target = models_dir / "intent-model.gguf"
    if not intent_target.exists():
        print(f"[download] Intent: {args.intent_repo}/{args.intent_file} …")
        downloaded = hf_hub_download(
            repo_id=args.intent_repo,
            filename=args.intent_file,
            local_dir=str(models_dir),
            local_dir_use_symlinks=False,
        )
        # hf_hub_download places the file in local_dir preserving the filename
        dl_path = Path(downloaded)
        if dl_path != intent_target:
            dl_path.rename(intent_target)
        print(f"[download] Intent: done ({intent_target})")
    else:
        print(f"[download] Intent model already present at {intent_target}")

    print("[download] All models ready.")


if __name__ == "__main__":
    main()
