import { useEffect, useRef } from 'react';
import type { Phase } from '../useVoiceAgent';

export function Orb({ phase, getLevel }: { phase: Phase; getLevel: () => number }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let raf = 0;
    let smooth = 0;
    const tick = () => {
      smooth = smooth * 0.75 + getLevel() * 0.25;
      ref.current?.style.setProperty('--level', smooth.toFixed(3));
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, [getLevel]);

  return (
    <div className="orb-wrap" data-phase={phase} ref={ref}>
      <div className="orb-halo" />
      <div className="orb" />
    </div>
  );
}
