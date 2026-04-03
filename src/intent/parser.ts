/**
 * Intent parser
 *
 * Converts a raw natural-language string into a structured Intent.
 * For now this uses simple regex matching; it will later be replaced
 * (or augmented) by a fast LLM call for richer understanding.
 */

/**
 * All supported intent kinds.
 * Extend this union as new action categories are added.
 */
export type IntentKind =
  | "goto_line"
  | "open_file"
  | "search"
  | "scroll_up"
  | "scroll_down"
  | "move_cursor_up"
  | "move_cursor_down"
  | "move_cursor_left"
  | "move_cursor_right"
  | "generate_code";

/**
 * A parsed intent ready for dispatch.
 */
export interface Intent {
  kind: IntentKind;
  params: Record<string, string | number>;
}

// ── Regex rules ────────────────────────────────────────────────
// Each rule maps a pattern to an intent factory.
// Order matters: first match wins.

interface Rule {
  pattern: RegExp;
  factory: (match: RegExpMatchArray) => Intent;
}

const rules: Rule[] = [
  // "go to line 42" / "goto 42" / "line 42"
  {
    pattern: /(?:go\s*to\s*line|goto|line)\s+(\d+)/i,
    factory: (m) => ({
      kind: "goto_line",
      params: { line: parseInt(m[1], 10) },
    }),
  },

  // "open file README.md" / "open README.md"
  {
    pattern: /open\s+(?:file\s+)?(.+)/i,
    factory: (m) => ({
      kind: "open_file",
      params: { path: m[1].trim() },
    }),
  },

  // "search TODO" / "find fixme"
  {
    pattern: /(?:search|find)\s+(.+)/i,
    factory: (m) => ({
      kind: "search",
      params: { query: m[1].trim() },
    }),
  },

  // "scroll up [N]" / "scroll down [N]"
  {
    pattern: /scroll\s+(up|down)(?:\s+(\d+))?/i,
    factory: (m) => ({
      kind: m[1].toLowerCase() === "up" ? "scroll_up" : "scroll_down",
      params: { lines: parseInt(m[2] ?? "10", 10) },
    }),
  },

  // "move up/down/left/right [N]" / "up 5" / "down"
  {
    pattern: /(?:move\s+)?(up|down|left|right)(?:\s+(\d+))?/i,
    factory: (m) => ({
      kind: `move_cursor_${m[1].toLowerCase()}` as IntentKind,
      params: { count: parseInt(m[2] ?? "1", 10) },
    }),
  },

  // "write ..." / "code ..." / "implement ..." — placeholder for LLM generation
  {
    pattern: /(?:write|code|implement|generate)\s+(.+)/i,
    factory: (m) => ({
      kind: "generate_code",
      params: { prompt: m[1].trim() },
    }),
  },
];

/**
 * Parse raw text into a structured Intent, or return null if
 * no rule matches.
 */
export function parseIntent(raw: string): Intent | null {
  const trimmed = raw.trim();

  for (const rule of rules) {
    const match = trimmed.match(rule.pattern);
    if (match) {
      return rule.factory(match);
    }
  }

  return null;
}
