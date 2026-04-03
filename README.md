# StagIAire

> An AI "intern" for peer programming inside VS Code.

StagIAire listens to your instructions — typed now, voice soon — and translates them into editor actions or delegates to an LLM for code generation.

## Features

- **Text command input** — `Ctrl+Shift+P` → *StagIAire: Ask Intern* — type natural-language instructions.
- **Editor navigation** — go to line, open files, search, scroll, move cursor.
- **Pluggable AI backend** — bring your own LLM (OpenAI, Anthropic, Ollama, …).
- **Voice input (planned)** — speech-to-text pipeline feeding the same intent engine.

## Getting started

```sh
# Install dependencies
pnpm install

# Compile
pnpm run compile

# Launch the Extension Development Host
# Press F5 in VS Code (or Run → Start Debugging)
```

## Usage

1. Open the Command Palette (`Ctrl+Shift+P`).
2. Run **StagIAire: Ask Intern**.
3. Type an instruction:
   - `go to line 42`
   - `open file src/extension.ts`
   - `search TODO`
   - `scroll down 20`
   - `up 5` / `left 3`

## Configuration

| Setting | Description | Default |
|---|---|---|
| `stagiaire.ai.provider` | AI provider (`none`, `openai`, `anthropic`, `ollama`) | `none` |
| `stagiaire.ai.apiKey` | API key for the provider | `""` |
| `stagiaire.ai.model` | Model name | `""` |
| `stagiaire.ai.endpoint` | Custom endpoint URL | `""` |

## Architecture

```
Input (text / voice)
  → Intent Parser (regex now, fast LLM later)
    → Dispatcher
      → Navigation actions  (pure VS Code API)
      → Code generation     (delegated to AI provider)
```

## License

GPL-3.0 — see [LICENSE](LICENSE).
