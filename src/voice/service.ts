/**
 * Voice service — orchestrates mic capture, sidecar HTTP client, and intent dispatch.
 *
 * Manages the lifecycle of the voice pipeline:
 *  1. Connect to the sidecar server (Docker container or standalone)
 *  2. Open/close the mic-capture webview
 *  3. POST audio to the sidecar and route responses into the intent/dispatch pipeline
 */

import * as vscode from "vscode";
import { Sidecar } from "./sidecar";
import { MicWebview } from "./mic";
import type { AudioResponse } from "./protocol";
import type { Intent, IntentKind } from "../intent/parser";
import { dispatchAction } from "../actions/dispatcher";

export class VoiceService implements vscode.Disposable {
  private _sidecar: Sidecar;
  private _mic: MicWebview | null = null;
  private _outputChannel: vscode.OutputChannel;
  private _extensionContext: vscode.ExtensionContext;
  private _listening = false;
  private _muted = true;
  private _statusBarItem: vscode.StatusBarItem;
  private _vadActive = false;

  constructor(
    context: vscode.ExtensionContext,
    outputChannel: vscode.OutputChannel,
  ) {
    this._extensionContext = context;
    this._outputChannel = outputChannel;
    this._sidecar = new Sidecar(outputChannel);

    this._statusBarItem = vscode.window.createStatusBarItem(
      vscode.StatusBarAlignment.Left,
      100,
    );
    this._statusBarItem.command = "stagia.toggleVoice";
    this._updateStatusBar();
    this._statusBarItem.show();
  }

  /**
   * Initialise — check sidecar is reachable and models are loaded.
   */
  async init(): Promise<void> {
    this._outputChannel.appendLine("[sidecar] connecting…");

    const ready = await this._sidecar.checkReady();
    if (!ready) {
      throw new Error(
        "Sidecar server is not reachable or models not loaded. " +
        "Start it with: docker compose up -d",
      );
    }

    this._outputChannel.appendLine("[sidecar] ready — models loaded");
  }

  /**
   * Toggle muted / unmuted.
   * When unmuted, voice capture is active and audio is processed.
   * When muted, mic capture stops and nothing is sent to the sidecar.
   */
  async toggle(): Promise<void> {
    if (this._muted) {
      await this.unmute();
    } else {
      this.mute();
    }
  }

  /**
   * Unmute — start capturing audio from the microphone.
   */
  async unmute(): Promise<void> {
    if (!this._sidecar.isRunning) {
      await this.init();
    }

    this._mic = new MicWebview(
      this._extensionContext,
      (pcmBase64, sampleRate) => {
        if (this._muted) {
          return;
        }
        this._processAudio(pcmBase64, sampleRate);
      },
    );
    this._mic.open();

    this._muted = false;
    this._listening = true;
    this._outputChannel.appendLine("[voice] unmuted — listening");
    this._updateStatusBar();
  }

  /**
   * Mute — stop capturing audio, nothing is processed.
   */
  mute(): void {
    this._mic?.close();
    this._mic = null;
    this._muted = true;
    this._listening = false;
    this._vadActive = false;
    this._outputChannel.appendLine("[voice] muted");
    this._updateStatusBar();
  }

  get isListening(): boolean {
    return this._listening;
  }

  get isMuted(): boolean {
    return this._muted;
  }

  dispose(): void {
    this.mute();
    this._sidecar.dispose();
    this._statusBarItem.dispose();
  }

  /**
   * Update the status bar icon to reflect muted/unmuted/speech state.
   */
  private _updateStatusBar(): void {
    if (this._muted) {
      this._statusBarItem.text = "$(mic-filled) StagIAire";
      this._statusBarItem.tooltip = "StagIAire: muted — click to unmute";
      this._statusBarItem.backgroundColor = undefined;
    } else if (this._vadActive) {
      this._statusBarItem.text = "$(pulse) StagIAire";
      this._statusBarItem.tooltip = "StagIAire: speech detected";
      this._statusBarItem.backgroundColor = new vscode.ThemeColor(
        "statusBarItem.warningBackground",
      );
    } else {
      this._statusBarItem.text = "$(unmute) StagIAire";
      this._statusBarItem.tooltip = "StagIAire: listening — click to mute";
      this._statusBarItem.backgroundColor = new vscode.ThemeColor(
        "statusBarItem.warningBackground",
      );
    }
  }

  // ── Internal ────────────────────────────────────────────────────

  /**
   * POST audio to the sidecar and handle the response.
   */
  private async _processAudio(
    pcmBase64: string,
    sampleRate: number,
  ): Promise<void> {
    try {
      const res = await this._sidecar.audio({
        pcm_base64: pcmBase64,
        sample_rate: sampleRate,
      });
      this._handleAudioResponse(res);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this._outputChannel.appendLine(`[voice] error: ${message}`);
    }
  }

  /**
   * Process the combined audio response from the sidecar.
   */
  private async _handleAudioResponse(res: AudioResponse): Promise<void> {
    // VAD
    const wasSpeech = this._vadActive;
    this._vadActive = res.vad.speech;

    if (res.vad.speech && !wasSpeech) {
      this._outputChannel.appendLine(
        `[voice] VAD start — speech detected (${res.vad.duration_ms}ms)`,
      );
    } else if (!res.vad.speech && wasSpeech) {
      this._outputChannel.appendLine(
        `[voice] VAD end — silence (${res.vad.duration_ms}ms)`,
      );
    }
    this._updateStatusBar();

    // Transcript
    if (res.transcript) {
      this._outputChannel.appendLine(
        `[voice] transcript: "${res.transcript.text}" (${res.transcript.duration_ms}ms)`,
      );
    }

    // Intent
    if (res.intent) {
      const intent: Intent = {
        kind: res.intent.kind as IntentKind,
        params: res.intent.params,
      };
      this._outputChannel.appendLine(
        `[voice] intent: ${intent.kind} ${JSON.stringify(intent.params)} (${res.intent.duration_ms}ms)`,
      );
      await dispatchAction(intent, this._outputChannel);
    }
  }
}
