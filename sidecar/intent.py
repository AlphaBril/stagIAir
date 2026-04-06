"""
Intent classification engine using llama-cpp-python with a GGUF-quantised Qwen model.

Runs two concurrent inferences to reduce latency:
  - Thread A: classifies the *kind* (a single token from a closed set)
  - Thread B: extracts the *params* (short JSON value)

Both load their own Llama instance (mmap shares the weights in memory)
so they can run on separate CPU threads without GIL contention on the C++ side.
"""

import json
import re
import time
from pathlib import Path

from llama_cpp import Llama


# ── Prompt templates ─────────────────────────────────────────

KIND_LIST = [
	"goto_line", "open_file", "search",
	"scroll_up", "scroll_down",
	"move_cursor_up", "move_cursor_down",
	"move_cursor_left", "move_cursor_right",
	"generate_code",
]

KIND_SYSTEM_PROMPT = f"""\
You are a voice-command classifier for a code editor.
Classify the user's sentence into exactly ONE of these command kinds:
{", ".join(KIND_LIST)}

Examples:
  "ouvre le fichier extension.ts" -> open_file
  "va à la ligne 42" -> goto_line
  "cherche TODO" -> search
  "scroll down" -> scroll_down
  "monte de 5 lignes" -> scroll_up
  "écris une fonction qui trie un tableau" -> generate_code

Respond with ONLY the kind name, nothing else."""

PARAMS_SYSTEM_PROMPT = """\
Extract structured parameters from this voice command for a code editor.
Return ONLY a JSON object with relevant fields from this list:
  number (int), query (string)
Only include fields that are clearly present in the command.
Examples:
  "open file extension.ts" -> {"query": "extension.ts"}
  "go to line 42" -> {"number": 42}
  "search TODO" -> {"query": "TODO"}
  "scroll down 20 lines" -> {"number": 20}
  "write a sort function" -> {"query": "write a sort function"}"""

# Default params when extraction fails
DEFAULT_PARAMS: dict[str, dict] = {
	"goto_line": {"line": 1},
	"open_file": {"path": ""},
	"search": {"query": ""},
	"scroll_up": {"lines": 10},
	"scroll_down": {"lines": 10},
	"move_cursor_up": {"count": 1},
	"move_cursor_down": {"count": 1},
	"move_cursor_left": {"count": 1},
	"move_cursor_right": {"count": 1},
	"generate_code": {"prompt": ""},
}

# Map generic extracted keys to kind-specific param names
PARAM_KEY_MAP: dict[str, dict[str, str]] = {
	"goto_line": {"number": "line"},
	"open_file": {"query": "path"},
	"search": {"query": "query"},
	"scroll_up": {"number": "lines"},
	"scroll_down": {"number": "lines"},
	"move_cursor_up": {"number": "count"},
	"move_cursor_down": {"number": "count"},
	"move_cursor_left": {"number": "count"},
	"move_cursor_right": {"number": "count"},
	"generate_code": {"query": "prompt"},
}

DEFAULT_GGUF_PATH = "/models/intent-model.gguf"

# Tuned for short intent classification — we never need a large context.
# Voice commands are ~20 tokens max; system prompt is ~150 tokens.
# 512 is plenty and keeps the KV cache small and fast.
MODEL_CONTEXT_SIZE = 512
# Number of CPU threads per Llama instance
MODEL_THREADS = 1


def _create_llama(model_path: str) -> Llama:
	"""Create a Llama instance tuned for fast short-sequence inference."""
	return Llama(
		model_path=model_path,
		n_ctx=MODEL_CONTEXT_SIZE,
		n_threads=MODEL_THREADS,
		n_batch=MODEL_CONTEXT_SIZE,
		use_mmap=True,
		verbose=False,
	)


class IntentEngine:
	"""Classify transcribed text into editor intents using a local GGUF model.

	Runs kind-classification first, then param-extraction sequentially
	using a single Llama instance.
	"""

	def __init__(self, model_name: str, models_dir: str) -> None:
		gguf_path = Path(models_dir) / "intent-model.gguf"
		if not gguf_path.exists():
			raise RuntimeError(
				f"Intent GGUF model not found at {gguf_path}. "
				"Run download_models.py first."
			)

		self._model_path = str(gguf_path)
		self._llm = _create_llama(self._model_path)

	# ── Low-level generation ─────────────────────────────────

	@staticmethod
	def _generate(llm: Llama, system: str, user: str, max_tokens: int) -> str:
		"""Run chat completion and return the assistant's response text."""
		result = llm.create_chat_completion(
			messages=[
				{"role": "system", "content": system},
				{"role": "user", "content": user},
			],
			max_tokens=max_tokens,
			temperature=0.0,
			top_p=1.0,
		)
		return result["choices"][0]["message"]["content"].strip()

	# ── Kind classification (Thread A) ───────────────────────

	def _classify_kind(self, text: str) -> str:
		"""Return a kind string from the closed set."""
		t0 = time.perf_counter()
		raw = self._generate(self._llm, KIND_SYSTEM_PROMPT, text, max_tokens=12)
		print(f"[intent] classify_kind: {(time.perf_counter() - t0) * 1000:.0f}ms -> {raw!r}", flush=True)
		cleaned = raw.strip().strip('"').lower()
		for kind in KIND_LIST:
			if kind in cleaned:
				return kind
		return "generate_code"

	# ── Param extraction (Thread B) ──────────────────────────

	def _extract_params(self, text: str) -> dict:
		"""Extract params as a generic JSON dict."""
		t0 = time.perf_counter()
		raw = self._generate(self._llm, PARAMS_SYSTEM_PROMPT, text, max_tokens=50)
		print(f"[intent] extract_params: {(time.perf_counter() - t0) * 1000:.0f}ms -> {raw!r}", flush=True)

		json_match = re.search(r"\{.*\}", raw, re.DOTALL)
		if json_match:
			try:
				return json.loads(json_match.group())
			except json.JSONDecodeError:
				pass
		return {}

	# ── Public API ───────────────────────────────────────────

	def classify(self, text: str) -> dict:
		"""Classify text into {kind, params} sequentially: kind first, then params."""
		kind = self._classify_kind(text)
		raw_params = self._extract_params(text)

		# Build final params: start with defaults, overlay extracted values
		params = dict(DEFAULT_PARAMS.get(kind, {}))
		key_map = PARAM_KEY_MAP.get(kind, {})
		for raw_key, raw_val in raw_params.items():
			mapped_key = key_map.get(raw_key)
			if mapped_key and mapped_key in params:
				params[mapped_key] = raw_val

		# generate_code always gets the original text as prompt fallback
		if kind == "generate_code" and not params.get("prompt"):
			params["prompt"] = text

		return {"kind": kind, "params": params}
