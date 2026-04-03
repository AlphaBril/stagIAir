/**
 * Code generation action
 *
 * Placeholder that will be wired to the AI provider layer once
 * a provider is configured. For now it simply notifies the user.
 */

import * as vscode from "vscode";
import type { AIProvider } from "../ai/provider";
import { getProvider } from "../ai/registry";

/**
 * Generate code from a natural-language prompt and insert it at the cursor.
 */
export async function generateCode(
  prompt: string,
  outputChannel: vscode.OutputChannel,
): Promise<void> {
  const provider: AIProvider | null = getProvider();

  if (!provider) {
    vscode.window.showInformationMessage(
      'StagIAire: no AI provider configured. Set one in Settings → "stagiaire.ai.provider".',
    );
    return;
  }

  outputChannel.appendLine(`[codegen] sending prompt to ${provider.name}…`);

  try {
    const result = await provider.complete(prompt);

    // Insert the generated text at the current cursor position
    const editor = vscode.window.activeTextEditor;
    if (editor) {
      await editor.edit((editBuilder) => {
        editBuilder.insert(editor.selection.active, result);
      });
    }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    vscode.window.showErrorMessage(`StagIAire codegen failed: ${message}`);
    outputChannel.appendLine(`[codegen] error: ${message}`);
  }
}
