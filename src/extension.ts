/**
 * StagIAire — VS Code Extension Entry Point
 *
 * Activates the extension and registers all commands.
 * This is the single entry point required by the VS Code extension host.
 */

import * as vscode from "vscode";
import { registerAskInternCommand } from "./commands/askIntern";

/**
 * Called by VS Code when the extension is activated.
 * Registers commands and initialises subsystems.
 */
export function activate(context: vscode.ExtensionContext): void {
  const outputChannel = vscode.window.createOutputChannel("StagIAire");
  outputChannel.appendLine("StagIAire is waking up…");

  // Register the main "ask the intern" command
  registerAskInternCommand(context, outputChannel);

  outputChannel.appendLine("StagIAire is ready.");
}

/**
 * Called by VS Code when the extension is deactivated.
 * Clean-up happens here (connections, listeners, etc.).
 */
export function deactivate(): void {
  // Nothing to dispose for now — future: close AI connections, stop STT stream.
}
