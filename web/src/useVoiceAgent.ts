import { useCallback, useEffect, useRef, useState } from 'react';
import { Mic, Player, toWav } from './audio';

export type Phase = 'offline' | 'idle' | 'listening' | 'userSpeaking' | 'transcribing' | 'thinking' | 'speaking';

export interface Metrics {
  stt_ms?: number;
  llm_first_token_ms?: number;
  first_audio_ms?: number;
  llm_ms?: number;
  total_ms?: number;
}

export interface Message {
  id: string;
  turn: number;
  role: 'user' | 'assistant';
  text: string;
  metrics?: Metrics;
  pending?: boolean;
  interrupted?: boolean;
}

export interface ServerConfig {
  whisper: string;
  llm: string;
  tts: string;
  language: string;
  voice: string;
  sample_rate: number;
}

export interface Settings {
  bargeIn: boolean;
  silenceMs: number;
}

const DEFAULT_SETTINGS: Settings = { bargeIn: false, silenceMs: 500 };
const SETTINGS_KEY = 's2s-settings';
// With barge-in off the mic stays closed while the bot talks, plus this tail so room echo dies out.
const ECHO_TAIL_MS = 300;

type ServerMsg =
  | ({ type: 'hello' } & ServerConfig)
  | { type: 'vad'; speaking: boolean }
  | { type: 'status'; state: 'idle' | 'transcribing' | 'thinking' | 'speaking'; turn: number }
  | ({ type: 'user'; turn: number; text: string } & Metrics)
  | { type: 'assistant_delta'; turn: number; text: string }
  | ({ type: 'metrics'; turn: number } & Metrics)
  | ({ type: 'assistant_end'; turn: number } & Metrics)
  | { type: 'interrupt'; turn: number }
  | { type: 'error'; turn?: number; message: string };

function loadSettings(): Settings {
  try {
    return { ...DEFAULT_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}') };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function pickMetrics(m: Metrics): Metrics {
  const { stt_ms, llm_first_token_ms, first_audio_ms, llm_ms, total_ms } = m;
  return Object.fromEntries(
    Object.entries({ stt_ms, llm_first_token_ms, first_audio_ms, llm_ms, total_ms }).filter(([, v]) => v != null),
  );
}

export function useVoiceAgent() {
  const [connected, setConnected] = useState(false);
  const [config, setConfig] = useState<ServerConfig | null>(null);
  const [live, setLive] = useState(false);
  const [userSpeaking, setUserSpeaking] = useState(false);
  const [serverState, setServerState] = useState<'idle' | 'transcribing' | 'thinking' | 'speaking'>('idle');
  const [playing, setPlaying] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettings] = useState<Settings>(loadSettings);

  const wsRef = useRef<WebSocket | null>(null);
  const micRef = useRef(new Mic());
  const playerRef = useRef(new Player());
  const settingsRef = useRef(settings);
  const sampleRate = useRef(24000);
  const minAudioTurn = useRef(0);
  const playingTurn = useRef(0);
  // Turn ids restart at 1 on every connection; scope message ids per connection so they never collide.
  const epoch = useRef(0);
  const msgId = (role: 'u' | 'a', turn: number) => `${epoch.current}-${role}${turn}`;

  const send = useCallback((msg: object) => {
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  }, []);

  const sendSettings = useCallback(() => {
    const s = settingsRef.current;
    send({ type: 'settings', barge_in: s.bargeIn, silence_ms: s.silenceMs });
  }, [send]);

  const updateMessage = useCallback((id: string, create: Message, fn: (m: Message) => Message) => {
    setMessages((ms) => {
      const i = ms.findIndex((m) => m.id === id);
      if (i < 0) return [...ms, fn(create)];
      const copy = ms.slice();
      copy[i] = fn(copy[i]);
      return copy;
    });
  }, []);

  const updateAssistant = useCallback(
    (turn: number, fn: (m: Message) => Message) =>
      updateMessage(msgId("a", turn), { id: msgId("a", turn), turn, role: 'assistant', text: '', pending: true }, fn),
    [updateMessage],
  );

  const handleAudio = useCallback((data: ArrayBuffer) => {
    const turn = new DataView(data).getUint32(0, true);
    if (turn < minAudioTurn.current) return;
    const player = playerRef.current;
    if (turn > playingTurn.current) {
      player.stop();
      playingTurn.current = turn;
    }
    player.play(new Int16Array(data, 4, (data.byteLength - 4) >> 1), sampleRate.current);
  }, []);

  const handleMessage = useCallback(
    (msg: ServerMsg) => {
      switch (msg.type) {
        case 'hello': {
          const { type: _t, ...cfg } = msg;
          setConfig(cfg);
          sampleRate.current = cfg.sample_rate;
          break;
        }
        case 'vad':
          setUserSpeaking(msg.speaking);
          break;
        case 'status':
          setServerState(msg.state);
          break;
        case 'user':
          if (msg.turn > playingTurn.current) playerRef.current.stop();
          updateMessage(
            msgId("u", msg.turn),
            { id: msgId("u", msg.turn), turn: msg.turn, role: 'user', text: '' },
            (m) => ({ ...m, text: msg.text, metrics: pickMetrics(msg) }),
          );
          break;
        case 'assistant_delta':
          updateAssistant(msg.turn, (m) => ({ ...m, text: m.text + msg.text }));
          break;
        case 'metrics':
          updateAssistant(msg.turn, (m) => ({ ...m, metrics: { ...m.metrics, ...pickMetrics(msg) } }));
          break;
        case 'assistant_end':
          updateAssistant(msg.turn, (m) => ({ ...m, pending: false, metrics: { ...m.metrics, ...pickMetrics(msg) } }));
          setServerState('idle');
          break;
        case 'interrupt':
          playerRef.current.stop();
          minAudioTurn.current = msg.turn + 1;
          setMessages((ms) =>
            ms.map((m) => (m.id === msgId("a", msg.turn) && m.pending ? { ...m, pending: false, interrupted: true } : m)),
          );
          setServerState('idle');
          break;
        case 'error':
          setError(msg.message);
          if (msg.turn != null) updateAssistant(msg.turn, (m) => ({ ...m, pending: false }));
          setServerState('idle');
          break;
      }
    },
    [updateAssistant, updateMessage],
  );

  useEffect(() => {
    let stopped = false;
    let retry: number | undefined;
    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;
      ws.onopen = () => {
        epoch.current += 1;
        setConnected(true);
        setError(null);
        minAudioTurn.current = playingTurn.current = 0;
        sendSettings();
      };
      ws.onclose = () => {
        if (wsRef.current === ws) {
          setConnected(false);
          setServerState('idle');
          setUserSpeaking(false);
          setMessages((ms) => (ms.some((m) => m.pending) ? ms.map((m) => ({ ...m, pending: false })) : ms));
        }
        if (!stopped) retry = window.setTimeout(connect, 1500);
      };
      ws.onmessage = (e: MessageEvent<ArrayBuffer | string>) => {
        if (typeof e.data === 'string') handleMessage(JSON.parse(e.data) as ServerMsg);
        else handleAudio(e.data);
      };
    };
    connect();
    const player = playerRef.current;
    player.onPlayingChange = setPlaying;
    return () => {
      stopped = true;
      window.clearTimeout(retry);
      wsRef.current?.close();
      player.onPlayingChange = undefined;
    };
  }, [handleAudio, handleMessage, sendSettings]);

  const startLive = useCallback(async () => {
    setError(null);
    try {
      await playerRef.current.unlock();
      await micRef.current.start((pcm) => {
        const ws = wsRef.current;
        if (ws?.readyState !== WebSocket.OPEN) return;
        const p = playerRef.current;
        if (!settingsRef.current.bargeIn && (p.playing || performance.now() - p.lastStopped < ECHO_TAIL_MS)) return;
        ws.send(pcm);
      });
      setLive(true);
    } catch (e) {
      micRef.current.stop();
      setError(e instanceof DOMException && e.name === 'NotAllowedError' ? 'Microphone permission was denied.' : String(e));
    }
  }, []);

  const stopLive = useCallback(() => {
    micRef.current.stop();
    setLive(false);
    setUserSpeaking(false);
  }, []);

  useEffect(() => () => micRef.current.stop(), []);

  const interrupt = useCallback(() => {
    playerRef.current.stop();
    send({ type: 'interrupt' });
  }, [send]);

  const sendText = useCallback(
    async (text: string) => {
      await playerRef.current.unlock();
      send({ type: 'text', text });
    },
    [send],
  );

  const resetConversation = useCallback(() => {
    playerRef.current.stop();
    send({ type: 'reset' });
    setMessages([]);
  }, [send]);

  const updateSettings = useCallback(
    (patch: Partial<Settings>) => {
      const next = { ...settingsRef.current, ...patch };
      settingsRef.current = next;
      setSettings(next);
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      sendSettings();
    },
    [sendSettings],
  );

  const uploadVoice = useCallback(async (blob: Blob, name: string) => {
    const { wav, seconds } = await toWav(blob);
    if (seconds < 5.5) throw new Error(`Voice sample is ${seconds.toFixed(1)}s; it must be longer than 5 seconds.`);
    const form = new FormData();
    form.append('file', wav, name);
    const res = await fetch('/api/voice', { method: 'POST', body: form });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail ?? 'Failed to set voice');
    setConfig(body as ServerConfig);
  }, []);

  const resetVoice = useCallback(async () => {
    const res = await fetch('/api/voice', { method: 'DELETE' });
    if (res.ok) setConfig((await res.json()) as ServerConfig);
  }, []);

  const getLevel = useCallback(
    () => (playerRef.current.playing ? playerRef.current.level : micRef.current.level),
    [],
  );

  let phase: Phase;
  if (!connected) phase = 'offline';
  else if (playing || serverState === 'speaking') phase = 'speaking';
  else if (userSpeaking) phase = 'userSpeaking';
  else if (serverState === 'transcribing' || serverState === 'thinking') phase = serverState;
  else phase = live ? 'listening' : 'idle';

  return {
    connected,
    config,
    live,
    phase,
    messages,
    error,
    settings,
    busy: playing || serverState !== 'idle',
    startLive,
    stopLive,
    interrupt,
    sendText,
    resetConversation,
    updateSettings,
    uploadVoice,
    resetVoice,
    getLevel,
    clearError: () => setError(null),
  };
}
