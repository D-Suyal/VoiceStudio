import { describe, expect, it } from 'vitest';
import { ApiError } from './client';
import {
  directedAbortMs,
  directedText,
  directorFailureMessage,
  isDirectorOffline,
  parseDirection,
} from './director';

function header(value: unknown): string {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  return btoa(String.fromCharCode(...bytes));
}

describe('director client', () => {
  it('reads the directed lines, Devanagari included', () => {
    const lines = [
      { text: 'आज हम fractions सीखेंगे।', emotion: 'explaining', intensity: 2, pause_after_ms: 350 },
      { text: 'क्या आपने pizza काटा है?', emotion: 'questioning', intensity: 2, pause_after_ms: 0 },
    ];
    expect(parseDirection(header({ source: 'llm:qwen3:8b', lines }))).toEqual(lines);
    expect(parseDirection(header({ source: 'llm', lines: [] }))).toEqual([]);
    expect(parseDirection(null)).toBeUndefined();
    expect(parseDirection('not base64 json')).toBeUndefined();
  });

  it('joins the lines into the spoken text, paragraphs apart', () => {
    expect(
      directedText([
        { text: 'एक।', emotion: 'neutral', intensity: 2, pause_after_ms: 350 },
        { text: 'दो।', emotion: 'neutral', intensity: 2, pause_after_ms: 700 },
        { text: 'तीन।', emotion: 'neutral', intensity: 2, pause_after_ms: 0 },
      ]),
    ).toBe('एक। दो।\n\nतीन।');
  });

  it('tells an offline Ollama apart from its other failures', () => {
    const offline = new ApiError(503, 'x', { detail: { code: 'ollama_offline', message: 'down' } });
    const missing = new ApiError(503, 'x', { detail: { code: 'ollama_model_missing', message: 'pull it' } });
    expect(isDirectorOffline(offline)).toBe(true);
    expect(isDirectorOffline(missing)).toBe(false);
    expect(directorFailureMessage(missing)).toBe('pull it');
    expect(directorFailureMessage(new ApiError(500, 'boom', { detail: 'boom' }))).toBeNull();
    expect(isDirectorOffline(new Error('ollama_offline'))).toBe(false);
  });

  it('gives a directed take more time than a plain one', () => {
    expect(directedAbortMs(60_000)).toBeGreaterThan(60_000 * 3);
  });
});
