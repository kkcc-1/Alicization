// The LivLiv 2.5D character (web/js/live2d.js, same model and code as the web page). Falls back to the logo when WebGL
// or the model is not available, so the layout never depends on it.
import type { Mood } from '@shared/assistant-cues';
import { useEffect, useRef, useState } from 'react';
import { cn } from '@/lib/utils';
import { loadLivLivModule, loadPresetsModule, type CharacterLike } from '@/types/web-modules';
import { chooseCharacter, DEFAULT_CHARACTER, readCharacter, useCharacterId, type Selection } from '@/lib/characters';

export interface CharacterHandle {
  character: CharacterLike | null;
}

interface CharacterProps {
  className?: string;
  focus?: 'bust' | 'full';
  onReady?: (c: CharacterLike | null, error?: string) => void;
  zoom?: number;
  mood?: Mood | null;
  preview?: Selection;
}

export function Character(props: CharacterProps) {
  const active = useCharacterId();
  const id = props.preview?.id ?? active;
  // Each player owns its WebGL context. A late load must never draw on the next model's canvas.
  return <CharacterCanvas key={id} {...props} id={id} />;
}

function CharacterCanvas({ id, className, focus = 'bust', onReady, zoom, mood = null, preview }: CharacterProps & { id: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const model = useRef<CharacterLike | null>(null);
  const [generation, setGeneration] = useState(0);
  const attempts = useRef(0);
  const [failed, setFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => { model.current?.setEmotion(mood); }, [mood, loaded]);
  useEffect(() => {
    let ch: CharacterLike | null = null;
    let alive = true;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let stable: ReturnType<typeof setTimeout> | undefined;
    const node = canvas.current!;
    // GPU recovery invalidates every LivLiv texture. Rebuild only the player, keeping
    // the window, voice engine and selected model alive. Bound retries on bad drivers.
    const recover = () => {
      if (!alive || retry) return;
      clearTimeout(stable);
      model.current = null;
      ch?.destroy();
      ch = null;
      setLoaded(false);
      setFailed(true);
      if (!preview) onReady?.(null);
      const delay = [300, 1200, 4000, 10000][attempts.current++];
      if (delay !== undefined) retry = setTimeout(() => setGeneration(g => g + 1), delay);
      else if (preview) onReady?.(null, 'WebGL unavailable');
    };
    const lost = (event: Event) => {
      event.preventDefault();
      recover();
    };
    node.addEventListener('webglcontextlost', lost);
    (async () => {
      try {
        const [{ Character: C }, { KUJIRA_BUST }, selected] = await Promise.all([
          loadLivLivModule(), loadPresetsModule(), preview ?? readCharacter(id),
        ]);
        if (!alive || retry) return;
        if (!selected) throw Error('Missing character');
        const preset = KUJIRA_BUST as { focus: Record<string, number>; expressions: unknown };
        ch = await C.load({
          canvas: node,
          modelUrl: selected.files,
          focus: focus === 'bust' ? { ...preset.focus, ...(zoom ? { zoom } : {}) } : 'full',
          expressions: preset.expressions,
        });
        if (!alive || retry) {
          ch.destroy();
          return;
        }
        model.current = ch;
        ch.start();
        setFailed(false);
        setLoaded(true);
        stable = setTimeout(() => { attempts.current = 0; }, 5000);
        onReady?.(ch);
      } catch (e) {
        if (!alive || retry) return;
        if (attempts.current > 0 || /webgl|context lost/i.test(String(e))) {
          recover();
          return;
        }
        setFailed(true);
        onReady?.(null, e instanceof Error ? e.message : String(e));
        if (!preview && id !== DEFAULT_CHARACTER) {
          try { chooseCharacter(DEFAULT_CHARACTER); } catch { /* storage blocked */ }
        }
      }
    })();
    return () => {
      alive = false;
      node.removeEventListener('webglcontextlost', lost);
      clearTimeout(retry);
      clearTimeout(stable);
      model.current = null;
      if (ch && !preview) onReady?.(null);
      ch?.destroy();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus, zoom, generation]);
  return (
    <div data-model-id={id} data-character={failed ? 'fallback' : loaded ? 'livliv' : 'loading'} data-mood={mood || 'neutral'} className={cn('relative', className)}>
      <canvas key={generation} ref={canvas} className={cn('absolute inset-0 size-full transition-opacity duration-300', loaded ? 'opacity-100' : 'opacity-0')} />
      {failed ? (
        <div className="absolute inset-0 flex items-center justify-center">
          <img src="./brand/app-256.png" alt="" className="w-1/2 max-w-40 rounded-[23%] opacity-90 shadow-soft" draggable={false} />
        </div>
      ) : null}
    </div>
  );
}
