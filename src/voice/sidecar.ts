/**
 * Sidecar HTTP client.
 *
 * Communicates with the Python sidecar server over HTTP/JSON.
 * The sidecar runs as a Docker container (or standalone) on a configurable port.
 */

import * as vscode from "vscode";
import * as http from "http";
import type {
  AudioRequest,
  HealthResponse,
  AudioResponse,
  TranscribeResponse,
} from "./protocol";

const DEFAULT_PORT = 8978;
const HEALTH_TIMEOUT_MS = 3_000;

export class Sidecar implements vscode.Disposable {
  private _baseUrl: string;
  private _ready = false;

  constructor(_outputChannel: vscode.OutputChannel) {
    const config = vscode.workspace.getConfiguration("stagiaire.voice");
    const port = config.get<number>("sidecarPort", DEFAULT_PORT);
    this._baseUrl = `http://localhost:${port}`;
  }

  /**
   * Check whether the sidecar server is reachable.
   */
  async isReachable(): Promise<boolean> {
    try {
      const body = await this._get<HealthResponse>("/health", HEALTH_TIMEOUT_MS);
      return body.status === "ok";
    } catch {
      return false;
    }
  }

  /**
   * Check whether models have been loaded.
   */
  async isModelReady(): Promise<boolean> {
    try {
      const body = await this._get<HealthResponse>("/health", HEALTH_TIMEOUT_MS);
      return body.ready;
    } catch {
      return false;
    }
  }

  /**
   * Check health and mark as running if ready.
   */
  async checkReady(): Promise<boolean> {
    const ready = await this.isModelReady();
    this._ready = ready;
    return ready;
  }

  get isRunning(): boolean {
    return this._ready;
  }

  /**
   * Send audio through the full pipeline (VAD → STT → intent).
   */
  async audio(req: AudioRequest): Promise<AudioResponse> {
    return this._post<AudioResponse>("/audio", req);
  }

  /**
   * Transcribe-only (no intent classification).
   */
  async transcribe(req: AudioRequest): Promise<TranscribeResponse> {
    return this._post<TranscribeResponse>("/transcribe", req);
  }

  dispose(): void {
    this._ready = false;
  }

  // ── Internal helpers ──────────────────────────────────────────

  private _get<T>(path: string, timeout?: number): Promise<T> {
    return this._request<T>("GET", path, undefined, timeout);
  }

  private _post<T>(path: string, body: unknown, timeout?: number): Promise<T> {
    return this._request<T>("POST", path, body, timeout);
  }

  private _request<T>(
    method: string,
    path: string,
    body?: unknown,
    timeout?: number,
  ): Promise<T> {
    const url = new URL(path, this._baseUrl);
    const payload = body ? JSON.stringify(body) : undefined;

    return new Promise<T>((resolve, reject) => {
      const req = http.request(
        {
          hostname: url.hostname,
          port: url.port,
          path: url.pathname,
          method,
          headers: payload
            ? {
                "Content-Type": "application/json",
                "Content-Length": Buffer.byteLength(payload),
              }
            : undefined,
          timeout: timeout ?? 120_000,
        },
        (res: http.IncomingMessage) => {
          const chunks: Buffer[] = [];
          res.on("data", (chunk: Buffer) => chunks.push(chunk));
          res.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf-8");
            if (res.statusCode && res.statusCode >= 400) {
              reject(new Error(`sidecar ${path} failed (${res.statusCode}): ${raw}`));
              return;
            }
            try {
              resolve(JSON.parse(raw) as T);
            } catch {
              reject(new Error(`sidecar ${path}: invalid JSON response`));
            }
          });
        },
      );

      req.on("error", (err: Error) => reject(err));
      req.on("timeout", () => {
        req.destroy();
        reject(new Error(`sidecar ${path}: request timed out`));
      });

      if (payload) {
        req.write(payload);
      }
      req.end();
    });
  }
}
