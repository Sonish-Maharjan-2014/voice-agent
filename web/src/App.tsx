import { useEffect } from 'react';
import { Orb } from './components/Orb';
import { SettingsPanel } from './components/SettingsPanel';
import { Composer, Transcript } from './components/Transcript';
import { useVoiceAgent, type Phase } from './useVoiceAgent';

const PHASE_LABEL: Record<Phase, string> = {
  offline: 'Connecting to server… (models may still be loading)',
  idle: 'Press start and talk',
  listening: 'Listening…',
  userSpeaking: 'Hearing you…',
  transcribing: 'Transcribing…',
  thinking: 'Thinking…',
  speaking: 'Speaking…',
};

export default function App() {
  const agent = useVoiceAgent();
  const { interrupt, busy } = agent;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && busy) interrupt();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [busy, interrupt]);

  return (
    <div className="app">
      <header>
        <h1>
          <span className="logo" /> Voice Agent
        </h1>
        <span className={`conn ${agent.connected ? 'on' : 'off'}`}>{agent.connected ? 'Connected' : 'Offline'}</span>
      </header>

      <main>
        <section className="stage">
          <Orb phase={agent.phase} getLevel={agent.getLevel} />
          <p className="phase">{PHASE_LABEL[agent.phase]}</p>
          <div className="controls">
            <button
              className={`primary ${agent.live ? 'live' : ''}`}
              disabled={!agent.connected}
              onClick={agent.live ? agent.stopLive : () => void agent.startLive()}
            >
              {agent.live ? 'End conversation' : 'Start conversation'}
            </button>
            <button className="ghost" disabled={!busy} onClick={interrupt} title="Esc">
              Stop reply
            </button>
          </div>
          <SettingsPanel
            config={agent.config}
            settings={agent.settings}
            connected={agent.connected}
            onSettings={agent.updateSettings}
            onUploadVoice={agent.uploadVoice}
            onResetVoice={agent.resetVoice}
            onResetConversation={agent.resetConversation}
          />
        </section>

        <section className="chat">
          <Transcript messages={agent.messages} />
          <Composer onSend={(t) => void agent.sendText(t)} disabled={!agent.connected} />
        </section>
      </main>

      {agent.error && (
        <div className="toast" role="alert">
          <span>{agent.error}</span>
          <button onClick={agent.clearError} aria-label="Dismiss">
            ×
          </button>
        </div>
      )}
    </div>
  );
}
