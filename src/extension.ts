/**
 * StagIAire — VS Code Extension Entry Point
 *
 * Activates the extension and registers all commands.
 * This is the single entry point required by the VS Code extension host.
 */

import * as vscode from "vscode";
import { registerAskInternCommand } from "./commands/askIntern";
import { VoiceService } from "./voice/service";

let voiceService: VoiceService | undefined;

/**
 * Called by VS Code when the extension is activated.
 * Registers commands and initialises subsystems.
 */
export function activate(context: vscode.ExtensionContext): void {
  const outputChannel = vscode.window.createOutputChannel("StagIAire");
  outputChannel.appendLine("StagIAire is waking up…");

  // Register the main "ask the intern" command
  registerAskInternCommand(context, outputChannel);

  // Voice service — manages sidecar + mic capture
  voiceService = new VoiceService(context, outputChannel);
  context.subscriptions.push(voiceService);

  // Toggle voice listening command
  context.subscriptions.push(
    vscode.commands.registerCommand("stagia.toggleVoice", async () => {
      try {
        await voiceService?.toggle();
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        vscode.window.showErrorMessage(`StagIAire voice: ${message}`);
        outputChannel.appendLine(`[voice] toggle error: ${message}`);
      }
    }),
  );

  outputChannel.appendLine("StagIAire is ready.");
}

/**
 * Called by VS Code when the extension is deactivated.
 * Clean-up happens here (connections, listeners, etc.).
 */
export function deactivate(): void {
  voiceService?.dispose();
  voiceService = undefined;
}
