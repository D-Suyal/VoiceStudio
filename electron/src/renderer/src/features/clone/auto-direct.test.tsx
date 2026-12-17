import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '@/lib/api/client';
import { cloneSettingsStore, patchCloneSettings } from '@/lib/store/clone-settings';
import { AutoDirectToggle, DirectorOfflineDialog } from './auto-direct';

const generation = vi.hoisted(() => ({
  directorOfflineTakeId: null as string | null,
  dismissDirectorOffline: vi.fn(),
  retryFailed: vi.fn(),
}));
vi.mock('@/hooks/use-generate', () => ({ useGenerateClone: () => generation }));
const start = vi.hoisted(() => vi.fn());
vi.mock('@/lib/api/director', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/api/director')>()),
  startDirector: start,
}));

describe('Auto pauses & emotion', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    generation.directorOfflineTakeId = null;
  });

  it('is on by default and the switch turns it off and on', () => {
    patchCloneSettings({ autoDirect: true });
    render(<AutoDirectToggle />);
    const toggle = screen.getByRole('button', { name: 'autoDirect.label' });
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(toggle);
    expect(cloneSettingsStore.state.autoDirect).toBe(false);
    fireEvent.click(toggle);
    expect(cloneSettingsStore.state.autoDirect).toBe(true);
  });

  it('stays closed until a take needs Ollama', () => {
    render(<DirectorOfflineDialog />);
    expect(screen.queryByText('autoDirect.offline_title')).toBeNull();
  });

  it('offers only to start Ollama, then retries the take', async () => {
    generation.directorOfflineTakeId = 'take-1';
    start.mockResolvedValue({ running: true });
    render(<DirectorOfflineDialog />);
    expect(screen.getByText('autoDirect.offline_title')).toBeTruthy();
    const buttons = screen.getAllByRole('button').filter((b) => b.textContent?.trim());
    expect(buttons.map((b) => b.textContent)).toEqual(['autoDirect.start']);
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(generation.retryFailed).toHaveBeenCalledWith('take-1'));
    expect(start).toHaveBeenCalledTimes(1);
    expect(generation.dismissDirectorOffline).toHaveBeenCalled();
  });

  it('says why Ollama could not start and keeps the same one action', async () => {
    generation.directorOfflineTakeId = 'take-2';
    start.mockRejectedValue(
      new ApiError(404, 'x', {
        detail: { code: 'ollama_not_installed', message: "Ollama isn't installed. Install it from ollama.com, then try again." },
      }),
    );
    render(<DirectorOfflineDialog />);
    fireEvent.click(screen.getByText('autoDirect.start'));
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('ollama.com'));
    expect(generation.retryFailed).not.toHaveBeenCalled();
    expect(screen.getByText('autoDirect.start')).toBeTruthy();
  });
});
