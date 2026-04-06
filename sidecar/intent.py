"""
Intent classification engine using onnxruntime-genai with a quantised Qwen model.

Runs two concurrent inferences to reduce latency:
  - Thread A: classifies the *kind* (a single token from a closed set)
  - Thread B: extracts the *params* (short JSON value)

Both share the same ONNX model but get independent Generator instances,
so they can run on separate CPU threads in parallel.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import onnxruntime_genai as og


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

The user speaks in French or English.
Examples:
  "ouvre le fichier extension.ts" -> open_file
  "va à la ligne 42" -> goto_line
  "cherche TODO" -> search
  "scroll down" -> scroll_down
  "monte de 5 lignes" -> scroll_up
  "écris une fonction qui trie un tableau" -> generate_code

Respond with ONLY the kind name, nothing else."""

# Per-kind param extraction prompts.  Each asks for just the value(s).
PARAMS_SYSTEM_PROMPTS: dict[str, str] = {
	"goto_line": (
		"Extract the line number from the user's voice command.\n"
		"Respond with ONLY a JSON object: {\"line\": <int>}"
	),
	"open_file": (
		"Extract the file path from the user's voice command.\n"
		"Respond with ONLY a JSON object: {\"path\": \"<string>\"}"
	),
	"search": (
		"Extract the search query from the user's voice command.\n"
		"Respond with ONLY a JSON object: {\"query\": \"<string>\"}"
	),
	"scroll_up": (
		"Extract how many lines to scroll from the user's voice command. Default 10.\n"
		"Respond with ONLY a JSON object: {\"lines\": <int>}"
	),
	"scroll_down": (
		"Extract how many lines to scroll from the user's voice command. Default 10.\n"
		"Respond with ONLY a JSON object: {\"lines\": <int>}"
	),
	"move_cursor_up": (
		"Extract the move count from the user's voice command. Default 1.\n"
		"Respond with ONLY a JSON object: {\"count\": <int>}"
	),
	"move_cursor_down": (
		"Extract the move count from the user's voice command. Default 1.\n"
		"Respond with ONLY a JSON object: {\"count\": <int>}"
	),
	"move_cursor_left": (
		"Extract the move count from the user's voice command. Default 1.\n"
		"Respond with ONLY a JSON object: {\"count\": <int>}"
	),
	"move_cursor_right": (
		"Extract the move count from the user's voice command. Default 1.\n"
		"Respond with ONLY a JSON object: {\"count\": <int>}"
	),
	"generate_code": (
		"Rewrite the user's voice command as a clear code-generation prompt in the same language.\n"
		"Respond with ONLY a JSON object: {\"prompt\": \"<string>\"}"
	),
}

# Default params when extraction fails or isn't needed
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

DEFAULT_MODEL_DIR_NAME = "intent-model"


def _find_model_subdir(model_path: Path) -> Path:
	"""Locate the actual model directory (may contain a 'model' subfolder)."""
	candidate = model_path / "model"
	if candidate.exists() and list(candidate.glob("*.onnx")):
		return candidate
	return model_path


def _chat_prompt(system: str, user: str) -> str:
	"""Build a Qwen2.5 chat-template prompt string."""
	return (
		f"<|im_start|>system\n{system}<|im_end|>\n"
		f"<|im_start|>user\n{user}<|im_end|>\n"
		f"<|im_start|>assistant\n"
	)


def _extract_assistant(raw: str) -> str:
	"""Pull out the assistant turn from a full generated sequence."""
	if "<|im_start|>assistant" in raw:
		raw = raw.split("<|im_start|>assistant")[-1]
	return raw.replace("<|im_end|>", "").strip()


class IntentEngine:
	"""Classify transcribed text into editor intents using a local ONNX SLM.

	Runs kind-classification and param-extraction in parallel threads
	to cut wall-clock latency roughly in half.
	"""

	def __init__(self, model_name: str, models_dir: str) -> None:
		model_path = Path(models_dir) / DEFAULT_MODEL_DIR_NAME
		if not model_path.exists():
			model_path = Path(models_dir) / model_name.replace("/", "--")
		if not model_path.exists():
			raise RuntimeError(
				f"Intent model not found at {model_path}. "
				"Run download_models.py first."
			)

		resolved = _find_model_subdir(model_path)
		self._model = og.Model(str(resolved))
		self._tokenizer = og.Tokenizer(self._model)
		self._pool = ThreadPoolExecutor(max_workers=2)

	# ── Low-level generation ─────────────────────────────────

	def _generate(self, prompt: str, max_new_tokens: int = 30) -> str:
		"""Run a single generation and return the raw decoded text."""
		tokens = self._tokenizer.encode(prompt)
		params = og.GeneratorParams(self._model)
		params.set_search_options(
			max_length=len(tokens) + max_new_tokens,
			do_sample=False,
			min_length=1,
		)
		generator = og.Generator(self._model, params)
		generator.append_tokens(tokens)
		while not generator.is_done():
			generator.generate_next_token()
		return self._tokenizer.decode(generator.get_sequence(0))

	# ── Kind classification (Thread A) ───────────────────────

	def _classify_kind(self, text: str) -> str:
		"""Return a kind string from the closed set."""
		prompt = _chat_prompt(KIND_SYSTEM_PROMPT, text)
		raw = _extract_assistant(self._generate(prompt, max_new_tokens=12))
		# Match against known kinds (fuzzy: strip whitespace, lowercase)
		cleaned = raw.strip().strip('"').lower()
		for kind in KIND_LIST:
			if kind in cleaned:
				return kind
		return "generate_code"

	# ── Param extraction (Thread B) ──────────────────────────

	def _extract_params(self, text: str) -> dict:
		"""Extract params by running all plausible param prompts.

		Since we don't know the kind yet (it's running in parallel),
		we use a generic extraction prompt that covers all param shapes.
		Once the kind resolves, we pick the right params.
		"""
		# Run a generic param extraction that returns a full JSON intent
		# so we can grab params regardless of which kind wins.
		generic_system = (
			"Extract structured parameters from this voice command for a code editor.\n"
			"Return ONLY a JSON object with relevant fields from this list:\n"
			'number (int), query (string)\n'
			"Only include fields that are clearly present in the command.\n"
			"Examples:\n"
			'  "ouvre extension.ts" -> {"query": "extension.ts"}\n'
			'  "va à la ligne 42" -> {"number": 42}\n'
			'  "cherche TODO" -> {"query": "TODO"}\n'
			'  "scroll down 20 lines" -> {"number": 20}\n'
			'  "écris une fonction de tri" -> {"query": "écris une fonction de tri"}\n'
		)
		prompt = _chat_prompt(generic_system, text)
		raw = _extract_assistant(self._generate(prompt, max_new_tokens=50))

		print(raw, flush=True)

		json_match = re.search(r"\{.*\}", raw, re.DOTALL)
		if json_match:
			try:
				return json.loads(json_match.group())
			except json.JSONDecodeError:
				pass
		return {}

	# ── Public API ───────────────────────────────────────────

	def classify(self, text: str) -> dict:
		"""Classify text into {kind, params} by running two inferences in parallel."""
		future_kind = self._pool.submit(self._classify_kind, text)
		future_params = self._pool.submit(self._extract_params, text)

		kind = future_kind.result()
		raw_params = future_params.result()

		# Merge extracted params with defaults for the resolved kind
		params = dict(DEFAULT_PARAMS.get(kind, {}))
		expected_keys = set(params.keys())
		for k, v in raw_params.items():
			if k in expected_keys:
				params[k] = v

		# Special case: generate_code always gets the original text as prompt
		if kind == "generate_code" and not params.get("prompt"):
			params["prompt"] = text

		return {"kind": kind, "params": params}
