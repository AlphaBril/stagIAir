"""
StagIAire sidecar — voice-to-intent HTTP server.

Runs as a FastAPI server (inside Docker) that exposes
REST endpoints for the voice pipeline: VAD, STT, intent classification.
Models are baked into the Docker image at build time.

Endpoints:
  GET  /health              — liveness / readiness check
  POST /audio               — full pipeline: VAD → STT → intent
  POST /transcribe          — STT only (no intent)
"""

import base64
import logging
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from stt import SttEngine
from intent import IntentEngine
from vad import VadEngine

DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
DEFAULT_INTENT_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
DEFAULT_MODELS_DIR = "/models"
DEFAULT_PORT = 8978

logger = logging.getLogger("stagiaire.sidecar")

app = FastAPI(title="StagIAire Sidecar", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Engines are loaded once at startup
_vad: VadEngine
_stt: SttEngine
_intent: IntentEngine


# ── Request / Response models ────────────────────────────────────

class AudioRequest(BaseModel):
	pcm_base64: str
	sample_rate: int = 16000


class HealthResponse(BaseModel):
	status: str
	ready: bool


class VadResult(BaseModel):
	speech: bool
	duration_ms: float


class TranscriptResult(BaseModel):
	text: str
	duration_ms: float


class IntentResult(BaseModel):
	kind: str
	params: dict
	duration_ms: float


class AudioResponse(BaseModel):
	vad: VadResult
	transcript: TranscriptResult | None = None
	intent: IntentResult | None = None


class TranscribeResponse(BaseModel):
	transcript: TranscriptResult


# ── Lifecycle ────────────────────────────────────────────────────

@app.on_event("startup")
def load_models() -> None:
	"""Load all engines when the server starts."""
	global _vad, _stt, _intent

	logger.info("loading VAD engine…")
	_vad = VadEngine()

	logger.info("loading STT engine (%s)…", DEFAULT_STT_MODEL)
	_stt = SttEngine(DEFAULT_STT_MODEL)

	logger.info("loading Intent engine (%s)…", DEFAULT_INTENT_MODEL)
	_intent = IntentEngine(DEFAULT_INTENT_MODEL, DEFAULT_MODELS_DIR)

	logger.info("all engines loaded — ready to serve")


# ── Endpoints ────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
	html_path = Path(__file__).parent / "home.html"
	return HTMLResponse(html_path.read_text())


@app.get("/health", response_model=HealthResponse)
def health():
	ready = _vad is not None and _stt is not None and _intent is not None
	return HealthResponse(status="ok", ready=ready)


@app.post("/audio", response_model=AudioResponse)
def audio(req: AudioRequest):
	pcm_bytes = base64.b64decode(req.pcm_base64)
	pcm = np.frombuffer(pcm_bytes, dtype=np.float32)

	# VAD
	t0 = time.perf_counter()
	has_speech = _vad.has_speech(pcm, req.sample_rate)
	vad_ms = (time.perf_counter() - t0) * 1000
	vad_result = VadResult(speech=has_speech, duration_ms=round(vad_ms, 1))

	print(vad_result, flush=True)

	if not has_speech:
		return AudioResponse(vad=vad_result)

	# STT
	t0 = time.perf_counter()
	text = _stt.transcribe(pcm, req.sample_rate)
	stt_ms = (time.perf_counter() - t0) * 1000
	transcript_result = TranscriptResult(text=text, duration_ms=round(stt_ms, 1))
	print(transcript_result, flush=True)

	# Intent classification
	t0 = time.perf_counter()
	result = _intent.classify(text)
	intent_ms = (time.perf_counter() - t0) * 1000
	intent_result = IntentResult(
		kind=result["kind"],
		params=result["params"],
		duration_ms=round(intent_ms, 1),
	)
	print(intent_result, flush=True)

	return AudioResponse(
		vad=vad_result,
		transcript=transcript_result,
		intent=intent_result,
	)


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(req: AudioRequest):
	pcm_bytes = base64.b64decode(req.pcm_base64)
	pcm = np.frombuffer(pcm_bytes, dtype=np.float32)

	t0 = time.perf_counter()
	text = _stt.transcribe(pcm, req.sample_rate)
	stt_ms = (time.perf_counter() - t0) * 1000

	return TranscribeResponse(
		transcript=TranscriptResult(text=text, duration_ms=round(stt_ms, 1)),
	)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="StagIAire sidecar server")
	parser.add_argument("--port", type=int, default=DEFAULT_PORT)
	parser.add_argument("--host", type=str, default="0.0.0.0")
	args = parser.parse_args()

	uvicorn.run(app, host=args.host, port=args.port, log_level="info")
