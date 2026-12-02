// AudioWorklet: mixes the captured tab audio to mono, downsamples it to 16 kHz
// with a box-filter decimator, converts to PCM16 and posts 100 ms frames.
export {};

declare const sampleRate: number;
declare function registerProcessor(name: string, ctor: unknown): void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
}

const TARGET_RATE = 16000;
const FRAME = 1600; // 100 ms at 16 kHz

class PcmCapture extends AudioWorkletProcessor {
  private ratio = sampleRate / TARGET_RATE;
  private acc = 0;
  private accCount = 0;
  private pos = 0;
  private out = new Int16Array(FRAME);
  private outIdx = 0;

  process(inputs: Float32Array[][]): boolean {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channels = input.length;
    const len = input[0].length;
    for (let i = 0; i < len; i++) {
      let x = 0;
      for (let c = 0; c < channels; c++) x += input[c][i];
      this.acc += x / channels;
      this.accCount++;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        const v = Math.max(-1, Math.min(1, this.acc / this.accCount));
        this.out[this.outIdx++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        this.acc = 0;
        this.accCount = 0;
        this.pos -= this.ratio;
        if (this.outIdx === FRAME) {
          const buf = this.out.buffer;
          this.port.postMessage(buf, [buf]);
          this.out = new Int16Array(FRAME);
          this.outIdx = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
