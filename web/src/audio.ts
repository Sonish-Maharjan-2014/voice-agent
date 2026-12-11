export const MIC_RATE = 16000;
const FRAME_SIZE = 512;

/** Microphone capture -> 16 kHz int16 frames via an AudioWorklet. */
export class Mic {
  private ctx?: AudioContext;
  private stream?: MediaStream;
  private node?: AudioWorkletNode;
  level = 0;

  async start(onFrame: (pcm: ArrayBuffer) => void) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.ctx = new AudioContext();
    await this.ctx.audioWorklet.addModule('/mic-processor.js');
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, 'mic-processor', {
      processorOptions: { targetRate: MIC_RATE, frameSize: FRAME_SIZE },
    });
    this.node.port.onmessage = (e: MessageEvent<{ pcm: ArrayBuffer; rms: number }>) => {
      this.level = this.level * 0.6 + Math.min(1, e.data.rms * 6) * 0.4;
      onFrame(e.data.pcm);
    };
    src.connect(this.node);
  }

  stop() {
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.node = this.stream = this.ctx = undefined;
    this.level = 0;
  }
}

/** Gap-free scheduled playback of streamed PCM chunks. */
export class Player {
  private ctx?: AudioContext;
  private analyser?: AnalyserNode;
  private sources = new Set<AudioBufferSourceNode>();
  private nextTime = 0;
  private levelBuf = new Float32Array(1024);
  playing = false;
  lastStopped = 0;
  onPlayingChange?: (playing: boolean) => void;

  /** Must be called from a user gesture so the browser allows audio output. */
  async unlock() {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state !== 'running') await this.ctx.resume();
  }

  play(pcm: Int16Array, sampleRate: number) {
    if (!this.ctx || !this.analyser || pcm.length === 0) return;
    const buffer = this.ctx.createBuffer(1, pcm.length, sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;

    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.analyser);
    // Small lead on the first chunk absorbs network/synthesis jitter.
    const start = Math.max(this.ctx.currentTime + (this.sources.size ? 0.01 : 0.08), this.nextTime);
    src.start(start);
    this.nextTime = start + buffer.duration;
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
      if (this.sources.size === 0) this.setPlaying(false);
    };
    this.setPlaying(true);
  }

  stop() {
    for (const s of this.sources) {
      s.onended = null;
      try {
        s.stop();
      } catch {
        /* already stopped */
      }
    }
    this.sources.clear();
    this.nextTime = 0;
    this.setPlaying(false);
  }

  get level() {
    if (!this.analyser || !this.playing) return 0;
    this.analyser.getFloatTimeDomainData(this.levelBuf);
    let sum = 0;
    for (const v of this.levelBuf) sum += v * v;
    return Math.min(1, Math.sqrt(sum / this.levelBuf.length) * 5);
  }

  private setPlaying(p: boolean) {
    if (p === this.playing) return;
    this.playing = p;
    if (!p) this.lastStopped = performance.now();
    this.onPlayingChange?.(p);
  }
}

/** Decode any browser-supported audio blob to a mono 24 kHz 16-bit WAV. */
export async function toWav(blob: Blob, rate = 24000): Promise<{ wav: Blob; seconds: number }> {
  const decodeCtx = new AudioContext();
  let decoded: AudioBuffer;
  try {
    decoded = await decodeCtx.decodeAudioData(await blob.arrayBuffer());
  } catch {
    throw new Error('This browser cannot decode that audio format. Try WAV, MP3, OGG or WebM.');
  } finally {
    void decodeCtx.close();
  }
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * rate), rate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const samples = (await offline.startRendering()).getChannelData(0);

  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const str = (o: number, s: string) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)));
  str(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  str(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return { wav: new Blob([view], { type: 'audio/wav' }), seconds: decoded.duration };
}
