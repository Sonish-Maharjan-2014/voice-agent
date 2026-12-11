import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import type { ServerConfig, Settings } from '../useVoiceAgent';

const RECORD_SECONDS = 12;

interface Props {
  config: ServerConfig | null;
  settings: Settings;
  connected: boolean;
  onSettings: (patch: Partial<Settings>) => void;
  onUploadVoice: (blob: Blob, name: string) => Promise<void>;
  onResetVoice: () => Promise<void>;
  onResetConversation: () => void;
}

export function SettingsPanel({
  config,
  settings,
  connected,
  onSettings,
  onUploadVoice,
  onResetVoice,
  onResetConversation,
}: Props) {
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [voiceMsg, setVoiceMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [recLeft, setRecLeft] = useState(0);
  const recorder = useRef<MediaRecorder | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => () => recorder.current?.stream.getTracks().forEach((t) => t.stop()), []);

  const applyVoice = async (blob: Blob, name: string) => {
    setVoiceBusy(true);
    setVoiceMsg(null);
    try {
      await onUploadVoice(blob, name);
      setVoiceMsg({ ok: true, text: 'Voice updated.' });
    } catch (e) {
      setVoiceMsg({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setVoiceBusy(false);
    }
  };

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (f) void applyVoice(f, f.name);
  };

  const toggleRecord = async () => {
    if (recorder.current) {
      recorder.current.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => chunks.push(e.data);
      let left = RECORD_SECONDS;
      setRecLeft(left);
      const timer = window.setInterval(() => {
        left -= 1;
        setRecLeft(left);
        if (left <= 0 && rec.state === 'recording') rec.stop();
      }, 1000);
      rec.onstop = () => {
        window.clearInterval(timer);
        stream.getTracks().forEach((t) => t.stop());
        recorder.current = null;
        setRecLeft(0);
        void applyVoice(new Blob(chunks, { type: rec.mimeType }), 'my-recording.wav');
      };
      recorder.current = rec;
      rec.start();
    } catch {
      setVoiceMsg({ ok: false, text: 'Microphone permission was denied.' });
    }
  };

  return (
    <div className="panel">
      <h3>Conversation</h3>
      <label className="row">
        <span>
          Barge-in
          <small>Interrupt the bot by talking. Use headphones to avoid echo.</small>
        </span>
        <input
          type="checkbox"
          className="switch"
          checked={settings.bargeIn}
          onChange={(e) => onSettings({ bargeIn: e.target.checked })}
        />
      </label>
      <label className="row col">
        <span>
          End-of-speech pause <b>{settings.silenceMs} ms</b>
          <small>Lower is snappier but may cut you off.</small>
        </span>
        <input
          type="range"
          min={250}
          max={1500}
          step={50}
          value={settings.silenceMs}
          onChange={(e) => onSettings({ silenceMs: Number(e.target.value) })}
        />
      </label>
      <button className="ghost" onClick={onResetConversation} disabled={!connected}>
        Clear conversation
      </button>

      <h3>Voice</h3>
      <p className="muted small">
        Current: <b>{config?.voice ?? '—'}</b>. Clone any voice from a clean 5–15 s sample.
      </p>
      <div className="btn-row">
        <button
          className="ghost"
          disabled={!connected || voiceBusy || recLeft > 0}
          onClick={() => fileInput.current?.click()}
        >
          Upload
        </button>
        <button className={`ghost ${recLeft ? 'recording' : ''}`} disabled={!connected || voiceBusy} onClick={toggleRecord}>
          {recLeft ? `Stop (${recLeft}s)` : 'Record'}
        </button>
        <button
          className="ghost"
          disabled={!connected || voiceBusy || config?.voice === 'default'}
          onClick={() => void onResetVoice()}
        >
          Default
        </button>
      </div>
      <input ref={fileInput} type="file" accept="audio/*" hidden onChange={onFile} />
      {voiceBusy && <p className="muted small">Processing voice…</p>}
      {voiceMsg && <p className={`small ${voiceMsg.ok ? 'ok' : 'err'}`}>{voiceMsg.text}</p>}

      {config && (
        <>
          <h3>Models</h3>
          <dl className="models">
            <dt>STT</dt>
            <dd>{config.whisper.split('/').pop()}</dd>
            <dt>LLM</dt>
            <dd>{config.llm}</dd>
            <dt>TTS</dt>
            <dd>{config.tts.split('/').pop()}</dd>
          </dl>
        </>
      )}
    </div>
  );
}
