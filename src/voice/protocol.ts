/**
 * Voice sidecar HTTP protocol types.
 *
 * Mirrors the Pydantic models exposed by the FastAPI sidecar server.
 */

// ── Request bodies (sent TO the sidecar) ────────────────────────

export interface AudioRequest {
  pcm_base64: string;
  sample_rate: number;
}

// ── Response bodies (received FROM the sidecar) ─────────────────

export interface HealthResponse {
  status: string;
  ready: boolean;
}

export interface VadResult {
  speech: boolean;
  duration_ms: number;
}

export interface TranscriptResult {
  text: string;
  duration_ms: number;
}

export interface IntentResult {
  kind: string;
  params: Record<string, string | number>;
  duration_ms: number;
}

export interface AudioResponse {
  vad: VadResult;
  transcript?: TranscriptResult;
  intent?: IntentResult;
}

export interface TranscribeResponse {
  transcript: TranscriptResult;
}
