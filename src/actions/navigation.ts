/**
 * Navigation actions
 *
 * Basic editor movement: goto line, open file, search, scroll, and
 * cursor movement. These are pure VS Code API calls — no AI needed.
 */

import * as vscode from "vscode";

/**
 * Move the cursor to the given 1-based line number in the active editor.
 */
export async function gotoLine(line: number): Promise<void> {
  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    vscode.window.showWarningMessage("StagIAire: no active editor.");
    return;
  }

  // VS Code positions are 0-based
  const zeroLine = Math.max(0, line - 1);
  const position = new vscode.Position(zeroLine, 0);
  editor.selection = new vscode.Selection(position, position);
  editor.revealRange(
    new vscode.Range(position, position),
    vscode.TextEditorRevealType.InCenter,
  );
}

/**
 * Open a file by path (workspace-relative or absolute).
 * Uses VS Code's quick-open as a fallback if the file isn't found directly.
 */
export async function openFile(filePath: string): Promise<void> {
  // Try workspace-relative first
  const workspaceFolders = vscode.workspace.workspaceFolders;
  if (workspaceFolders) {
    const uri = vscode.Uri.joinPath(workspaceFolders[0].uri, filePath);
    try {
      const doc = await vscode.workspace.openTextDocument(uri);
      await vscode.window.showTextDocument(doc);
      return;
    } catch {
      // Fall through to absolute / quick-open
    }
  }

  // Try absolute path
  try {
    const uri = vscode.Uri.file(filePath);
    const doc = await vscode.workspace.openTextDocument(uri);
    await vscode.window.showTextDocument(doc);
  } catch {
    // Last resort: trigger the built-in quick-open with the query pre-filled
    await vscode.commands.executeCommand("workbench.action.quickOpen", filePath);
  }
}

/**
 * Trigger a workspace-wide search for the given query.
 */
export async function search(query: string): Promise<void> {
  await vscode.commands.executeCommand("workbench.action.findInFiles", {
    query,
    triggerSearch: true,
  });
}

/**
 * Scroll the active editor up or down by the given number of lines.
 */
export async function scrollEditor(
  direction: "up" | "down",
  lines: number,
): Promise<void> {
  const command =
    direction === "up" ? "editorScroll" : "editorScroll";

  await vscode.commands.executeCommand(command, {
    to: direction,
    by: "line",
    value: lines,
  });
}

/**
 * Move the cursor in the active editor.
 */
export async function moveCursor(
  direction: "up" | "down" | "left" | "right",
  count: number,
): Promise<void> {
  const commandMap: Record<string, string> = {
    up: "cursorUp",
    down: "cursorDown",
    left: "cursorLeft",
    right: "cursorRight",
  };

  const command = commandMap[direction];

  // VS Code cursor commands move one step per invocation
  for (let i = 0; i < count; i++) {
    await vscode.commands.executeCommand(command);
  }
}
