import { useEffect, useRef, useState, type FormEvent } from 'react';
import type { Message, Metrics } from '../useVoiceAgent';

const fmt = (ms: number) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`);

function MetricsRow({ m, role }: { m?: Metrics; role: Message['role'] }) {
  if (!m) return null;
  const items: [string, number | undefined][] =
    role === 'user'
      ? [['STT', m.stt_ms]]
      : [
          ['first token', m.llm_first_token_ms],
          ['first audio', m.first_audio_ms],
          ['total', m.total_ms],
        ];
  const shown = items.filter((x): x is [string, number] => x[1] != null);
  if (!shown.length) return null;
  return (
    <div className="metrics">
      {shown.map(([k, v]) => (
        <span key={k}>
          {k} <b>{fmt(v)}</b>
        </span>
      ))}
    </div>
  );
}

export function Transcript({ messages }: { messages: Message[] }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  if (!messages.length) {
    return (
      <div className="transcript empty">
        <p>No messages yet.</p>
        <p className="muted">Start a conversation and speak, or type a message below.</p>
      </div>
    );
  }

  return (
    <div className="transcript">
      {messages.map((m) => (
        <div key={m.id} className={`msg ${m.role}`}>
          <div className="bubble">
            {m.text ||
              (m.pending ? (
                <span className="dots">
                  <i />
                  <i />
                  <i />
                </span>
              ) : null)}
            {m.pending && m.text && <span className="caret" />}
            {m.interrupted && <span className="tag">interrupted</span>}
          </div>
          <MetricsRow m={m.metrics} role={m.role} />
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}

export function Composer({ onSend, disabled }: { onSend: (text: string) => void; disabled: boolean }) {
  const [text, setText] = useState('');
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    onSend(t);
    setText('');
  };
  return (
    <form className="composer" onSubmit={submit}>
      <input
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder={disabled ? 'Waiting for server…' : 'Type a message (it will be spoken back)…'}
        disabled={disabled}
      />
      <button type="submit" className="primary" disabled={disabled || !text.trim()}>
        Send
      </button>
    </form>
  );
}
