/**
 * Microphone capture via a hidden webview.
 *
 * VS Code extensions have no direct access to the microphone.
 * We use a WebviewPanel with getUserMedia to capture PCM audio,
 * then post chunks back to the extension host as base64.
 */

import * as vscode from "vscode";

type AudioChunkCallback = (pcmBase64: string, sampleRate: number) => void;

export class MicWebview implements vscode.Disposable {
  private _panel: vscode.WebviewPanel | null = null;
  private _context: vscode.ExtensionContext;
  private _onChunk: AudioChunkCallback;

  constructor(
    context: vscode.ExtensionContext,
    onChunk: AudioChunkCallback,
  ) {
    this._context = context;
    this._onChunk = onChunk;
  }

  /**
   * Open the mic-capture webview panel.
   */
  open(): void {
    if (this._panel) {
      return;
    }

    this._panel = vscode.window.createWebviewPanel(
      "stagiaireMic",
      "StagIAire Mic",
      { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
      {
        enableScripts: true,
        retainContextWhenHidden: true,
      },
    );

    this._panel.webview.html = this._getHtml();

    this._panel.webview.onDidReceiveMessage(
      (msg: { type: string; pcm_base64?: string; sample_rate?: number; error?: string }) => {
        if (msg.type === "audio_chunk" && msg.pcm_base64 && msg.sample_rate) {
          this._onChunk(msg.pcm_base64, msg.sample_rate);
        } else if (msg.type === "error") {
          vscode.window.showErrorMessage(
            `StagIAire mic: ${msg.error ?? "unknown error"}`,
          );
        }
      },
      undefined,
      this._context.subscriptions,
    );

    this._panel.onDidDispose(() => {
      this._panel = null;
    });
  }

  /**
   * Close the webview and stop capturing.
   */
  close(): void {
    this._panel?.dispose();
    this._panel = null;
  }

  dispose(): void {
    this.close();
  }

  // ── Webview HTML ────────────────────────────────────────────────

  private _getHtml(): string {
    // The webview captures audio via AudioWorklet, resamples to 16 kHz
    // mono float32, and sends 2-second chunks to the extension host.
    return /* html */ `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta
    http-equiv="Content-Security-Policy"
    content="default-src 'none'; script-src 'unsafe-inline'; media-src *; connect-src *;"
  />
  <style>
    body {
      font-family: var(--vscode-font-family);
      color: var(--vscode-foreground);
      padding: 12px;
      font-size: 13px;
    }
    #status { margin-top: 8px; }
  </style>
</head>
<body>
  <p>Microphone capture active.</p>
  <div id="status">Initialising…</div>
  <script>
    const vscode = acquireVsCodeApi();
    const TARGET_SAMPLE_RATE = 16000;
    const CHUNK_DURATION_S = 2;
    const CHUNK_SIZE = TARGET_SAMPLE_RATE * CHUNK_DURATION_S;

    let buffer = new Float32Array(0);

    async function start() {
      const statusEl = document.getElementById("status");
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            sampleRate: TARGET_SAMPLE_RATE,
            echoCancellation: true,
            noiseSuppression: true,
          },
        });

        const audioCtx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
        const source = audioCtx.createMediaStreamSource(stream);

        // ScriptProcessorNode — works everywhere, simple for our needs
        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        processor.onaudioprocess = (e) => {
          const input = e.inputBuffer.getChannelData(0);
          const combined = new Float32Array(buffer.length + input.length);
          combined.set(buffer);
          combined.set(input, buffer.length);
          buffer = combined;

          // Send a chunk when we have enough samples
          while (buffer.length >= CHUNK_SIZE) {
            const chunk = buffer.slice(0, CHUNK_SIZE);
            buffer = buffer.slice(CHUNK_SIZE);

            // Convert Float32Array to base64
            const bytes = new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
            let binary = "";
            for (let i = 0; i < bytes.length; i++) {
              binary += String.fromCharCode(bytes[i]);
            }
            const b64 = btoa(binary);

            vscode.postMessage({
              type: "audio_chunk",
              pcm_base64: b64,
              sample_rate: TARGET_SAMPLE_RATE,
            });
          }
        };

        source.connect(processor);
        processor.connect(audioCtx.destination);
        statusEl.textContent = "Listening…";
      } catch (err) {
        statusEl.textContent = "Error: " + err.message;
        vscode.postMessage({ type: "error", error: err.message });
      }
    }

    start();
  </script>
</body>
</html>`;
  }
}
