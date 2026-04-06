"""
Intent classification engine using zero-shot NLI (multilingual MiniLM).

- Kind: classified via zero-shot NLI (single forward pass, ~50-100ms on CPU)
- Params: extracted via regex (instant) + NLI comparison (for testing)

Both regex and NLI results for params are printed so we can compare.
"""

import re
import time
from pathlib import Path

import numpy as np
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer


# ── Intent definitions ───────────────────────────────────────

KIND_LIST = [
	"goto_line", "open_file", "search",
	"scroll_up", "scroll_down",
	"move_cursor_up", "move_cursor_down",
	"move_cursor_left", "move_cursor_right",
	"generate_code",
]

# Natural-language hypotheses for zero-shot NLI classification.
# The model scores each hypothesis against the input text.
KIND_HYPOTHESES = {
	"goto_line": "This is a command to go to a specific line number.",
	"open_file": "This is a command to open a file.",
	"search": "This is a command to search for text.",
	"scroll_up": "This is a command to scroll up.",
	"scroll_down": "This is a command to scroll down.",
	"move_cursor_up": "This is a command to move the cursor up.",
	"move_cursor_down": "This is a command to move the cursor down.",
	"move_cursor_left": "This is a command to move the cursor left.",
	"move_cursor_right": "This is a command to move the cursor right.",
	"generate_code": "This is a request to write or generate code.",
}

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

# ── Regex patterns for param extraction ──────────────────────
# Multilingual patterns to extract numbers and "the rest" from voice commands.

# Matches integers (digits or common spoken numbers)
_SPOKEN_NUMBERS: dict[str, int] = {
	# French
	"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
	"cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
	"dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
	"quinze": 15, "seize": 16, "vingt": 20, "trente": 30,
	"quarante": 40, "cinquante": 50, "soixante": 60,
	"cent": 100, "mille": 1000,
	# English
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
	"six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
	"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
	"fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
	"nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
	"fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
	"ninety": 90, "hundred": 100, "thousand": 1000,
}

# Verbs/words to strip when extracting the "object" of a command
_STRIP_PREFIXES = re.compile(
	r"^(?:ouvre|ouvrir|open|va\s+[àa]\s+la\s+ligne|go\s+to\s+line|"
	r"cherche|chercher|search|find|recherche|"
	r"scroll\s+(?:up|down)|monte|descend[s]?|"
	r"(?:d[ée]place|move)\s+(?:le\s+)?curseur\s+(?:vers\s+)?(?:le\s+)?(?:haut|bas|gauche|droite|up|down|left|right)|"
	r"[eé]cris|write|g[eé]n[eè]re|generate|create|cr[eé]e[r]?)\s*"
	r"(?:le\s+fichier\s+|le\s+|la\s+|l['']|de\s+|du\s+|des\s+|for\s+|the\s+file\s+|file\s+)?",
	re.IGNORECASE,
)

# NLI hypotheses for param extraction (for comparison testing)
PARAM_HYPOTHESES_NUMBER = "This text contains a specific number."
PARAM_HYPOTHESES_FILENAME = "This text mentions a file name or file path."
PARAM_HYPOTHESES_QUERY = "This text contains a search query or text to find."
PARAM_HYPOTHESES_CODE_REQUEST = "This text is a request describing code to write."

DEFAULT_NLI_MODEL_DIR = "intent-nli"


def _parse_number(text: str) -> int | None:
	"""Extract a number from text, handling both digits and spoken numbers."""
	# Try digit match first
	m = re.search(r"\b(\d+)\b", text)
	if m:
		return int(m.group(1))

	# Try compound spoken numbers (e.g. "quarante-trois" = 43, "twenty five" = 25)
	words = re.split(r"[\s\-]+", text.lower())
	total = 0
	found = False
	for w in words:
		if w in _SPOKEN_NUMBERS:
			val = _SPOKEN_NUMBERS[w]
			if val >= 100:
				total = (total if total else 1) * val
			else:
				total += val
			found = True
	return total if found else None


def _extract_object(text: str) -> str:
	"""Strip known command prefixes to extract the object/argument."""
	result = _STRIP_PREFIXES.sub("", text).strip().rstrip(".")
	return result


class IntentEngine:
	"""Classify transcribed text into editor intents using zero-shot NLI.

	Uses a multilingual NLI model (MiniLM) for instant classification
	and regex for param extraction.  NLI param extraction runs alongside
	regex for comparison logging.
	"""

	def __init__(self, model_name: str, models_dir: str) -> None:
		nli_path = Path(models_dir) / DEFAULT_NLI_MODEL_DIR
		if not nli_path.exists():
			raise RuntimeError(
				f"Intent NLI model not found at {nli_path}. "
				"Run download_models.py first."
			)

		self._tokenizer = AutoTokenizer.from_pretrained(str(nli_path))
		self._model = ORTModelForSequenceClassification.from_pretrained(str(nli_path))
		# Pre-read label mapping: typically {0: contradiction, 1: neutral, 2: entailment}
		self._entailment_id = self._model.config.label2id.get("entailment", 2)

	# ── Zero-shot NLI ────────────────────────────────────────

	def _zero_shot(self, premise: str, hypotheses: dict[str, str]) -> dict[str, float]:
		"""Score each hypothesis against the premise via NLI.
		Returns {label: entailment_probability}."""
		pairs = list(hypotheses.items())
		# Batch all hypothesis pairs in one forward pass
		inputs = self._tokenizer(
			[premise] * len(pairs),
			[h for _, h in pairs],
			return_tensors="np",
			padding=True,
			truncation=True,
			max_length=128,
		)
		logits = self._model(**inputs).logits
		# Softmax over the 3 NLI classes, take entailment probability
		exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
		probs = exp / exp.sum(axis=1, keepdims=True)
		entail_probs = probs[:, self._entailment_id]
		return {label: float(entail_probs[i]) for i, (label, _) in enumerate(pairs)}

	# ── Kind classification ──────────────────────────────────

	def _classify_kind(self, text: str) -> tuple[str, dict[str, float]]:
		"""Classify intent kind via zero-shot NLI. Returns (kind, scores)."""
		t0 = time.perf_counter()
		scores = self._zero_shot(text, KIND_HYPOTHESES)
		elapsed = (time.perf_counter() - t0) * 1000
		best = max(scores, key=scores.get)
		print(f"[intent] classify_kind: {elapsed:.0f}ms -> {best} (scores: { {k: f'{v:.2f}' for k, v in sorted(scores.items(), key=lambda x: -x[1])[:3]} })", flush=True)
		return best, scores

	# ── Param extraction: regex ──────────────────────────────

	def _extract_params_regex(self, text: str, kind: str) -> dict:
		"""Extract params using regex patterns. Fast and deterministic."""
		t0 = time.perf_counter()
		params = dict(DEFAULT_PARAMS.get(kind, {}))

		if kind == "goto_line":
			num = _parse_number(text)
			if num is not None:
				params["line"] = num

		elif kind == "open_file":
			obj = _extract_object(text)
			if obj:
				params["path"] = obj

		elif kind == "search":
			obj = _extract_object(text)
			if obj:
				params["query"] = obj

		elif kind in ("scroll_up", "scroll_down"):
			num = _parse_number(text)
			if num is not None:
				params["lines"] = num

		elif kind in ("move_cursor_up", "move_cursor_down", "move_cursor_left", "move_cursor_right"):
			num = _parse_number(text)
			if num is not None:
				params["count"] = num

		elif kind == "generate_code":
			obj = _extract_object(text)
			params["prompt"] = obj if obj else text

		elapsed = (time.perf_counter() - t0) * 1000
		print(f"[intent] params_regex: {elapsed:.1f}ms -> {params}", flush=True)
		return params

	# ── Param extraction: NLI (for comparison) ───────────────

	def _extract_params_nli(self, text: str, kind: str) -> dict:
		"""Extract params using NLI classification. For comparison only."""
		t0 = time.perf_counter()

		# Determine what type of param this kind expects
		param_hypotheses = {
			"number": PARAM_HYPOTHESES_NUMBER,
			"filename": PARAM_HYPOTHESES_FILENAME,
			"query": PARAM_HYPOTHESES_QUERY,
			"code_request": PARAM_HYPOTHESES_CODE_REQUEST,
		}
		scores = self._zero_shot(text, param_hypotheses)
		best_type = max(scores, key=scores.get)

		params = dict(DEFAULT_PARAMS.get(kind, {}))

		# NLI can tell us the TYPE of param, but for the actual VALUE
		# we still need extraction. Use _extract_object / _parse_number
		# but let NLI decide which one to apply.
		if best_type == "number":
			num = _parse_number(text)
			if num is not None:
				# Map number to the right param key for this kind
				if "line" in params:
					params["line"] = num
				elif "lines" in params:
					params["lines"] = num
				elif "count" in params:
					params["count"] = num
		elif best_type == "filename":
			obj = _extract_object(text)
			if obj and "path" in params:
				params["path"] = obj
		elif best_type == "query":
			obj = _extract_object(text)
			if obj and "query" in params:
				params["query"] = obj
		elif best_type == "code_request":
			obj = _extract_object(text)
			if "prompt" in params:
				params["prompt"] = obj if obj else text

		elapsed = (time.perf_counter() - t0) * 1000
		print(f"[intent] params_nli:   {elapsed:.1f}ms -> {params} (type={best_type}, scores: { {k: f'{v:.2f}' for k, v in sorted(scores.items(), key=lambda x: -x[1])[:3]} })", flush=True)
		return params

	# ── Public API ───────────────────────────────────────────

	def classify(self, text: str) -> dict:
		"""Classify text into {kind, params}.

		Runs regex and NLI param extraction side-by-side for comparison.
		Returns the regex result (used as source of truth).
		"""
		kind, _ = self._classify_kind(text)
		params_regex = self._extract_params_regex(text, kind)
		# NLI params run for comparison logging only
		self._extract_params_nli(text, kind)

		return {"kind": kind, "params": params_regex}
