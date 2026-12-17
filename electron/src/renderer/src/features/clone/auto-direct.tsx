/**
 * Lingo (fork): "Auto pauses & emotion" on the Voice Cloning composer.
 *
 * On (the default), the plain script goes through the director before it is
 * spoken: punctuation, an emotion for each sentence and natural pauses.
 * The director needs Ollama on this computer; when it isn't running the take
 * fails with one way forward: start Ollama and try the same take again.
 */
import { useState } from 'react';
import { LoaderCircleIcon, SpeechIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { useGenerateClone } from '@/hooks/use-generate';
import { describeError } from '@/lib/api/client';
import { directorFailureMessage, startDirector } from '@/lib/api/director';
import { rendererTask } from '@/lib/global-error-recovery';
import { setCloneSetting, useCloneSetting } from '@/lib/store/clone-settings';
import { cn } from '@/lib/utils';

/** The composer's on/off switch for directed takes. */
export function AutoDirectToggle() {
  const { t } = useTranslation();
  const on = useCloneSetting('autoDirect');
  return (
    <Button
      type="button"
      variant="ghost"
      size="lg"
      aria-pressed={on}
      title={t('autoDirect.hint')}
      onClick={() => setCloneSetting('autoDirect', !on)}
      className={cn(
        'px-2.5',
        on ? 'bg-primary/10 text-primary hover:bg-primary/15' : 'text-muted-foreground hover:text-foreground',
      )}
    >
      <SpeechIcon aria-hidden="true" />
      <span className="hidden @min-[640px]/composer:inline">{t('autoDirect.label')}</span>
    </Button>
  );
}

/** "Ollama isn't running": the only action starts it and retries the take. */
export function DirectorOfflineDialog() {
  const { t } = useTranslation();
  const { directorOfflineTakeId, dismissDirectorOffline, retryFailed } = useGenerateClone();
  const [starting, setStarting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const open = Boolean(directorOfflineTakeId);

  const close = () => {
    setProblem(null);
    dismissDirectorOffline();
  };

  const startAndRetry = () =>
    rendererTask(async () => {
      if (!directorOfflineTakeId) return;
      setStarting(true);
      setProblem(null);
      try {
        await startDirector();
        const takeId = directorOfflineTakeId;
        close();
        retryFailed(takeId);
      } catch (error) {
        setProblem(directorFailureMessage(error) ?? describeError(error));
      } finally {
        setStarting(false);
      }
    });

  return (
    // The one action is starting Ollama; Escape still dismisses it without one.
    <Dialog open={open} onOpenChange={(next) => !next && !starting && close()}>
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle>{t('autoDirect.offline_title')}</DialogTitle>
          <DialogDescription>{t('autoDirect.offline_body')}</DialogDescription>
        </DialogHeader>
        {problem && (
          <p role="alert" className="text-sm text-destructive">
            {problem}
          </p>
        )}
        <DialogFooter>
          <Button onClick={startAndRetry} disabled={starting} aria-busy={starting}>
            {starting && (
              <LoaderCircleIcon
                className="animate-spin motion-reduce:animate-none"
                data-icon="inline-start"
                aria-hidden="true"
              />
            )}
            {starting ? t('autoDirect.starting') : t('autoDirect.start')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
