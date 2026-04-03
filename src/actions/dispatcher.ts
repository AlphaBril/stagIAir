/**
 * Action dispatcher
 *
 * Routes a parsed Intent to the correct handler.
 * Each handler lives in its own file under src/actions/.
 */

import * as vscode from "vscode";
import type { Intent } from "../intent/parser";
import { gotoLine } from "./navigation";
import { openFile } from "./navigation";
import { search } from "./navigation";
import { scrollEditor, moveCursor } from "./navigation";
import { generateCode } from "./codegen";

/**
 * Dispatch an intent to the matching action handler.
 */
export async function dispatchAction(
  intent: Intent,
  outputChannel: vscode.OutputChannel,
): Promise<void> {
  switch (intent.kind) {
    case "goto_line":
      await gotoLine(intent.params.line as number);
      break;

    case "open_file":
      await openFile(intent.params.path as string);
      break;

    case "search":
      await search(intent.params.query as string);
      break;

    case "scroll_up":
      await scrollEditor("up", intent.params.lines as number);
      break;

    case "scroll_down":
      await scrollEditor("down", intent.params.lines as number);
      break;

    case "move_cursor_up":
    case "move_cursor_down":
    case "move_cursor_left":
    case "move_cursor_right": {
      const direction = intent.kind.replace("move_cursor_", "") as
        | "up"
        | "down"
        | "left"
        | "right";
      await moveCursor(direction, intent.params.count as number);
      break;
    }

    case "generate_code":
      await generateCode(intent.params.prompt as string, outputChannel);
      break;

    default:
      vscode.window.showWarningMessage(
        `StagIAire: unhandled intent kind "${intent.kind}"`,
      );
  }
}
