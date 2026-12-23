/*
 * Hmatsu recorder AudioWorkletProcessor.
 *
 * Runs on the audio thread. It receives microphone frames, resamples them to
 * 16 kHz mono with a stateful linear interpolator, converts the result to
 * Int16 PCM and posts small chunks to the main thread (which repackages them
 * into the same 6 s WAV segments the app has always sent to /transcribe).
 *
 * The context may run at the device rate (48 kHz, 44.1 kHz, ...) even when the
 * page asked for 16 kHz: browsers are allowed to ignore the sampleRate option.
 * `sampleRate` below is the rate the context actually runs at, so the ratio is
 * derived here and resampling always happens when needed.
 *
 * processorOptions:
 *   targetSampleRate {number}  output rate, default 16000
 *   frameSize        {number}  samples per posted chunk, default 2048 (~128 ms)
 */
class HmatsuRecorderProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetSampleRate > 0 ? opts.targetSampleRate : 16000;
    // `sampleRate` is a global in the worklet scope: the real context rate.
    this.ratio = sampleRate / this.targetRate; // input samples per output sample
    this.frameSize = opts.frameSize > 0 ? opts.frameSize : 2048;
    this.frame = new Int16Array(this.frameSize);
    this.fill = 0;
    this.pos = 0; // fractional read position in the current input block
    this.prev = 0; // last input sample of the previous block
    this.port.onmessage = (e) => {
      const msg = e.data || {};
      if (msg.type === "flush") this.flush();
    };
  }

  push(v) {
    const s = v < -1 ? -1 : v > 1 ? 1 : v;
    this.frame[this.fill++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.fill === this.frame.length) this.flush();
  }

  flush() {
    if (!this.fill) return;
    const out = this.frame.slice(0, this.fill);
    this.fill = 0;
    this.port.postMessage(out);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    let data = input[0];
    const n = data.length;
    if (!n) return true;

    // Microphones are usually mono; if the device gives more channels, mix
    // them down instead of silently keeping only the first one.
    if (input.length > 1) {
      const mix = new Float32Array(n);
      for (let c = 0; c < input.length; c++) {
        const ch = input[c];
        for (let i = 0; i < n; i++) mix[i] += ch[i] / input.length;
      }
      data = mix;
    }

    if (this.ratio === 1) {
      for (let i = 0; i < n; i++) this.push(data[i]);
      return true;
    }

    let pos = this.pos;
    for (;;) {
      let v;
      if (pos < 0) {
        // Between the previous block's last sample (-1) and data[0] (0).
        v = this.prev + (pos + 1) * (data[0] - this.prev);
      } else if (pos < n - 1) {
        const i = Math.floor(pos);
        const f = pos - i;
        v = data[i] + (data[i + 1] - data[i]) * f;
      } else {
        break; // interpolation needs the next block
      }
      this.push(v);
      pos += this.ratio;
    }
    this.pos = pos - n;
    this.prev = data[n - 1];
    return true;
  }
}

registerProcessor("athan-recorder", HmatsuRecorderProcessor);
