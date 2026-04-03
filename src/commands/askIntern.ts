/**
 * askIntern command
 *
 * Opens an input box for the user to type a natural-language instruction.
 * The instruction is parsed into an Intent and dispatched to the
 * appropriate action handler.
 *
 * This serves as the text-based fallback; a future voice/STT module
 * will feed the same pipeline.
 */

import * as vscode from "vscode";
import { parseIntent } from "../intent/parser";
import { dispatchAction } from "../actions/dispatcher";

export function registerAskInternCommand(
  context: vscode.ExtensionContext,
  outputChannel: vscode.OutputChannel,
): void {
  const disposable = vscode.commands.registerCommand(
    "stagia.askIntern",
    async () => {
      // Prompt the user for a natural-language instruction
      const input = await vscode.window.showInputBox({
        prompt: "Tell the intern what to do…",
        placeHolder: 'e.g. "go to line 42", "open file README.md", "search TODO"',
      });

      if (!input) {
        return; // user cancelled
      }

      outputChannel.appendLine(`[askIntern] received: "${input}"`);

      // Parse the raw text into a structured intent
      const intent = parseIntent(input);

      if (!intent) {
        vscode.window.showWarningMessage(
          `StagIAire didn't understand: "${input}"`,
        );
        return;
      }

      outputChannel.appendLine(
        `[askIntern] parsed intent: ${intent.kind} ${JSON.stringify(intent.params)}`,
      );

      // Dispatch the intent to the matching action handler
      await dispatchAction(intent, outputChannel);
    },
  );

  context.subscriptions.push(disposable);
}
