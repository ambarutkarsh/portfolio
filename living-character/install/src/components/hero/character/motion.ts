/** Small, exact building blocks for movement. Everything takes real time, nothing depends on the frame rate. */

export const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
/** close to linear around 0, eases into +-limit instead of hitting it */
export const soft = (v: number, limit: number) => limit * Math.tanh(v / limit);

/** Damped spring, solved exactly for a target that stands still during dt. */
export class Spring {
  v = 0;
  constructor(public x = 0) {}

  /** @param w speed in rad/s (about 5 / w seconds to settle)  @param z damping, 1 = no overshoot */
  to(target: number, dt: number, w: number, z = 1) {
    const d = this.x - target, e = Math.exp(-z * w * dt);
    if (z >= 1) {
      const j = this.v + w * d;
      this.x = target + (d + j * dt) * e;
      this.v = (this.v - w * j * dt) * e;
    } else {
      const q = w * Math.sqrt(1 - z * z), c = Math.cos(q * dt), s = Math.sin(q * dt), k = (this.v + z * w * d) / q;
      this.x = target + e * (d * c + k * s);
      this.v = e * (this.v * c - (q * d + z * w * k) * s);
    }
    return this.x;
  }
}

/** Two springs in a row. A muscle does not jump to full speed: this starts as softly as it stops. */
export class Follow {
  private readonly intent = new Spring();
  private readonly body = new Spring();
  get x() { return this.body.x; }
  get v() { return this.body.v; }
  to(target: number, dt: number, w: number) {
    this.intent.to(target, dt, w * 1.7);
    return this.body.to(this.intent.x, dt, w);
  }
}

const slope = (i: number, seed: number) => {
  const s = Math.sin(i * 127.1 + seed * 311.7) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
};
const wave = (t: number, seed: number) => {
  const i = Math.floor(t), f = t - i, u = f * f * f * (f * (f * 6 - 15) + 10);
  return 2 * mix(slope(i, seed) * f, slope(i + 1, seed) * (f - 1), u);
};
/** Slow wandering around 0, about -1..1. Never repeats, no rhythm to spot. `t` in units of the typical swing time. */
export const drift = (t: number, seed: number) => 0.75 * wave(t, seed) + 0.35 * wave(t * 2.17 + 31.4, seed + 7.7);
