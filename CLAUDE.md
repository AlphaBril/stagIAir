# CLAUDE.md — StagIAire developer guide for AI assistants

## Project overview

StagIAire is a VS Code extension that acts as an AI "intern" for peer programming.
It accepts voice (future) or text instructions and translates them into editor actions
(navigation, search, file opening) or delegates to an LLM for code generation.

## Tech stack

- **Language:** TypeScript (strict mode)
- **Runtime:** Node.js
- **Platform:** VS Code Extension API (vscode ^1.85.0)
- **Package manager:** pnpm (installed via npm into .npm-global)
- **OS:** NixOS — dependencies are managed via `shell.nix` + direnv

## Repository layout

```
src/
  extension.ts          — entry point (activate / deactivate)
  commands/
    askIntern.ts        — the "stagia.askIntern" command (input box → intent → dispatch)
  intent/
    parser.ts           — regex-based intent parser (will be augmented with fast LLM)
  actions/
    dispatcher.ts       — routes Intent → action handler
    navigation.ts       — goto line, open file, search, scroll, cursor movement
    codegen.ts          — code generation via AI provider
  ai/
    provider.ts         — AIProvider interface & types
    registry.ts         — provider factory registry + settings resolution
```

## Common commands

```sh
pnpm install            # install dependencies
pnpm run compile        # build (tsc)
pnpm run watch          # build in watch mode
pnpm run typecheck      # type-check without emitting
pnpm run lint           # eslint
```

## Conventions

- Comments explaining the code are expected in this project.
- All source files live under `src/`.
- One concern per file; keep files small and focused.
- AI provider implementations go in `src/ai/providers/<name>.ts` and must implement the `AIProvider` interface.
- Intent rules go in `src/intent/parser.ts` (regex) or a future LLM-based parser.
- Navigation / editor actions go in `src/actions/`.

## Adding a new AI provider

1. Create `src/ai/providers/<name>.ts` implementing `AIProvider` from `../provider`.
2. Call `registerProvider("<name>", factory)` from `../registry`.
3. Add the name to the `enum` in `package.json` → `contributes.configuration` → `stagiaire.ai.provider`.
