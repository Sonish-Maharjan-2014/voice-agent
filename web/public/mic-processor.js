// Captures microphone audio, low-pass filters + resamples it to 16 kHz,
// and posts fixed-size int16 frames (plus an RMS level) to the main thread.
class MicProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    this.targetRate = opts.targetRate || 16000;
    this.frameSize = opts.frameSize || 512;
    this.ratio = sampleRate / this.targetRate;
    // One-pole low-pass (~7 kHz) to limit aliasing before decimation.
    this.alpha = this.ratio > 1 ? 1 - Math.exp((-2 * Math.PI * 7000) / sampleRate) : 1;
    this.lp = 0;
    this.input = new Float32Array(0);
    this.pos = 0;
    this.out = new Int16Array(this.frameSize);
    this.outLen = 0;
    this.sumSq = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;

    const buf = new Float32Array(this.input.length + ch.length);
    buf.set(this.input);
    for (let i = 0; i < ch.length; i++) {
      this.lp += this.alpha * (ch[i] - this.lp);
      buf[this.input.length + i] = this.lp;
    }

    let pos = this.pos;
    while (pos + 1 < buf.length) {
      const i = Math.floor(pos);
      const f = pos - i;
      const s = Math.max(-1, Math.min(1, buf[i] * (1 - f) + buf[i + 1] * f));
      this.sumSq += s * s;
      this.out[this.outLen++] = s * 0x7fff;
      if (this.outLen === this.frameSize) {
        const rms = Math.sqrt(this.sumSq / this.frameSize);
        this.port.postMessage({ pcm: this.out.buffer, rms }, [this.out.buffer]);
        this.out = new Int16Array(this.frameSize);
        this.outLen = 0;
        this.sumSq = 0;
      }
      pos += this.ratio;
    }
    const keep = Math.floor(pos);
    this.input = buf.slice(keep);
    this.pos = pos - keep;
    return true;
  }
}

registerProcessor('mic-processor', MicProcessor);
