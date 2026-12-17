/**
 * Lingo (fork): "Auto pauses & emotion" on the Voice Cloning screen.
 *
 * A directed take goes to `/lingo/tts/speak`, which needs Ollama on this
 * computer. When Ollama isn't running the backend answers with the
 * `ollama_offline` code, and the screen offers one action: start Ollama
 * (`/lingo/tts/director/start`) and try the take again.
 */
import { ApiError, apiJson } from './client';
import type { DirectedLine } from './types';

export const SPEAK_PATH = '/lingo/tts/speak';
export const DIRECTOR_OFFLINE = 'ollama_offline';

interface DirectorDetail {
  code: string;
  message: string;
}

function directorDetail(error: unknown): DirectorDetail | null {
  if (!(error instanceof ApiError)) return null;
  const detail = error.payload?.detail;
  if (!detail || typeof detail !== 'object') return null;
  const { code, message } = detail as Record<string, unknown>;
  return typeof code === 'string' && code.startsWith('ollama_') && typeof message === 'string'
    ? { code, message }
    : null;
}

/** The take failed only because Ollama isn't running. */
export function isDirectorOffline(error: unknown): boolean {
  return directorDetail(error)?.code === DIRECTOR_OFFLINE;
}

/** The backend's own sentence for a director failure (model missing, can't start), or null. */
export function directorFailureMessage(error: unknown): string | null {
  return directorDetail(error)?.message ?? null;
}

export interface DirectorStatus {
  running: boolean;
  model: string;
  model_present: boolean;
  installed: boolean;
  local: boolean;
  url: string;
}

/** Start the local Ollama and wait until it answers (up to ~30 s on the backend). */
export function startDirector(): Promise<DirectorStatus> {
  return apiJson<DirectorStatus>('/lingo/tts/director/start', { method: 'POST' });
}

/** The directed lines from `X-Lingo-Direction` (base64 JSON), or undefined. */
export function parseDirection(header: string | null): DirectedLine[] | undefined {
  if (!header) return undefined;
  try {
    const bytes = Uint8Array.from(atob(header), (c) => c.charCodeAt(0));
    const parsed: unknown = JSON.parse(new TextDecoder().decode(bytes));
    const lines = (parsed as { lines?: unknown }).lines;
    if (!Array.isArray(lines)) return undefined;
    return lines.filter(
      (line): line is DirectedLine =>
        !!line && typeof line.text === 'string' && typeof line.emotion === 'string',
    );
  } catch {
    return undefined;
  }
}

/** The directed text as one script: paragraph breaks where the director paused longest. */
export function directedText(lines: DirectedLine[]): string {
  return lines
    .map((line, index) =>
      index + 1 < lines.length ? line.text + (line.pause_after_ms >= 700 ? '\n\n' : ' ') : line.text,
    )
    .join('')
    .trim();
}

/**
 * How long a directed take may run: the model directs first, then every line
 * is its own render, so allow several plain takes' budget plus the direction.
 */
export function directedAbortMs(plainBudgetMs: number): number {
  return plainBudgetMs * 3 + 180_000;
}
