/**
 * What he does and why. No DOM in here: senses go in (cursor, touch, chat), a Frame comes out.
 *
 * One rule keeps everything smooth: decisions only ever change targets, and every target is reached
 * through a spring. So anything can be interrupted at any moment without a jump.
 */
import { poseArm, type ArmFrame, type ArmName, type ArmPose } from "./arms";
import { clamp, drift, Follow, mix, smooth, soft, Spring } from "./motion";
import { restFrame, type Frame } from "./renderer";
import { MOUTHS, type MouthShape, type Rig } from "./rig";
import { duration, sounds, speak, type Sound } from "./speech";

export type Mode = "idle" | "wave" | "chai" | "phone" | "think" | "talk" | "tug";

/** longest step of the simulation; one frame at 60 Hz takes two */
const STEP = 1 / 120;
/** head turn of the artist's side views, radians */
const TURN = 0.45, NOD = 0.4;
/** eyeball radius in drawing px */
const EYE = 34;
const DEG = Math.PI / 180;
/** seconds without any activity before he reaches for his chai or phone */
const BORED = 12;
/** how far his face can be pulled, drawing px */
const PULL = 178;
/** the lips need this long to form a sound, so they start that much earlier */
const LAG = 0.035;

const NEUTRAL: ArmPose = { show: 0, swing: 0, wrist: 0, x: 0, y: 0, sip: 0, tilt: 0 };
const LEFT: ArmName[] = ["chai", "phone", "think"];

interface Act {
  kind: Exclude<Mode, "idle" | "tug">;
  t: number;
  /** when he is done, seconds; Infinity = until told otherwise */
  end: number;
  /** personal timing of this performance */
  beat: number;
  sounds: Sound[];
  /** when the first sound starts */
  speech: number;
  sips: number;
}

export class Character {
  readonly frame: Frame = restFrame();
  private readonly rig: Rig;
  private readonly random: () => number;
  private readonly seed: number;
  private t = 0;

  // senses
  private cursor = { x: 0, y: 0, known: false, moved: -99, still: { x: 0, y: 0 } };
  private active = 0;
  private attention = new Spring();
  private tired = 0;

  // what he does
  private act: Act | null = null;
  private nextAct: "chai" | "phone" = "chai";
  private rest = BORED;
  private grab: { x: number; y: number; dx: number; dy: number } | null = null;
  private greet = 0;

  // body
  private yaw = new Follow();
  private pitch = new Follow();
  private roll = new Follow();
  private lead = new Spring();
  private leanX = new Follow();
  private twist = new Follow();
  private raise = [new Spring(), new Spring()];
  private posture = { yaw: 0, pitch: 0, roll: 0, x: 0, next: 5 };
  private stance = { yaw: new Follow(), pitch: new Follow(), roll: new Follow(), x: new Follow() };
  private breath = 0;

  // face
  private eyeX = new Spring();
  private eyeY = new Spring();
  private dart = { x: 0, y: 0, next: 1 };
  private glance = { x: 0, y: 0, until: 0, next: 4 };
  private blink = { t: 9, next: 1.6, again: false };
  private lid = new Spring();
  private looks = [new Spring(), new Spring(), new Spring()];
  private lips = MOUTHS.map(() => new Spring());
  private spoken = new Float32Array(MOUTHS.length);

  // hands
  private show = { wave: new Spring(), chai: new Spring(), phone: new Spring(), think: new Spring() };
  private pose: Record<ArmName, ArmPose> = { wave: { ...NEUTRAL }, chai: { ...NEUTRAL }, phone: { ...NEUTRAL }, think: { ...NEUTRAL } };
  private sip = new Follow();
  private tilt = new Follow();
  private swinging = new Spring();
  private swingT = 0;
  private tap = new Spring();

  // pulled face
  private pullX = new Spring();
  private pullY = new Spring();
  private holdX = new Spring(630);
  private holdY = new Spring(480);

  private readonly lipsAt: (yaw: number, pitch: number) => [number, number];
  private readonly chinAt: (yaw: number, pitch: number) => [number, number];

  constructor(rig: Rig, random: () => number = Math.random) {
    this.rig = rig;
    this.random = random;
    this.seed = random() * 1000;
    this.lipsAt = follower(rig, 600, 612);
    this.chinAt = follower(rig, 590, 700);
  }

  // ---- senses ----------------------------------------------------------------------------

  /** Cursor position relative to the point between his eyes, in units of the distance he is "away" from the screen. */
  lookAt(x: number, y: number) {
    const c = this.cursor;
    if (!c.known || Math.hypot(x - c.still.x, y - c.still.y) > 0.012) { c.moved = this.t; c.still = { x, y }; }
    c.x = x; c.y = y; c.known = true;
  }
  /** the cursor left, or there is none */
  lookAway() { this.cursor.known = false; }

  /** Something happened on the page. He puts chai and phone away and pays attention again. */
  notice() {
    this.active = this.t;
    if (this.act?.kind === "chai" || this.act?.kind === "phone") this.finish();
  }

  // ---- things he can be asked to do --------------------------------------------------------

  get mode(): Mode { return this.grab ? "tug" : this.act?.kind ?? "idle"; }
  get busy() { return !!this.grab || !!this.act; }
  /** nothing is going on that would need more than 60 pictures a second */
  get calm() { return !this.busy && !this.cursor.known && Math.abs(this.yaw.v) + Math.abs(this.pitch.v) < 0.25 && this.t - this.active > 1; }
  get mouth(): MouthShape | "rest" {
    let best = 0.5, name: MouthShape | "rest" = "rest";
    MOUTHS.forEach((m, i) => { if (this.frame.mouth[i] > best) { best = this.frame.mouth[i]; name = m; } });
    return name;
  }

  hello(text = "HELLO", slow = 2) {
    const list = sounds(text, slow), beat = 0.94 + this.random() * 0.12;
    this.start({ kind: "wave", end: Math.max(2.15, duration(list) + 1.25) * beat, beat, sounds: list, speech: 0.34 });
    this.greet = 1;
  }
  say(text: string) {
    // first the cup leaves his lips, the hand his chin or his eyes the phone, then he speaks
    const list = sounds(text), now = this.act?.kind, speech = now === "chai" ? 0.5 : now === "think" || now === "phone" ? 0.3 : 0.08;
    this.start({ kind: "talk", end: speech + duration(list) + 0.17, sounds: list, speech });
  }
  think() { this.start({ kind: "think", end: Infinity }); }
  /** these two he also starts himself when nobody does anything */
  drink() { this.start({ kind: "chai", end: Infinity, sips: this.random() < 0.35 ? 2 : 1, beat: this.random() }); }
  scroll() { this.start({ kind: "phone", end: 3.6 + this.random() * 1.8, beat: this.random() }); }
  /** Stop whatever it is and come back to rest. */
  finish() {
    if (this.act) { this.act = null; this.rest = BORED * (0.85 + this.random() * 0.5); this.active = this.t; }
  }
  private start(a: Partial<Act> & Pick<Act, "kind" | "end">) {
    this.act = { t: 0, beat: 1, sounds: [], speech: 0, sips: 1, ...a };
    this.active = this.t;
  }

  /** Take hold of his face at a point of the drawing. */
  hold(x: number, y: number) {
    this.act = null;
    this.grab = { x, y, dx: 0, dy: 0 };
    this.active = this.t;
    if (Math.hypot(this.pullX.x, this.pullY.x) < 2) { this.holdX.x = x; this.holdY.x = y; this.holdX.v = this.holdY.v = 0; }
  }
  /** Pull by this much, in drawing px. */
  pull(dx: number, dy: number) {
    if (!this.grab) return;
    const d = Math.hypot(dx, dy) || 1, k = soft(d, PULL) / d;
    this.grab.dx = dx * k; this.grab.dy = dy * k;
    this.active = this.t;
  }
  release() {
    if (!this.grab) return;
    const far = Math.hypot(this.grab.dx, this.grab.dy);
    this.grab = null;
    this.active = this.t;
    if (far > 30) { this.blink.next = this.t + 0.16; this.blink.again = true; this.greet = 0.8; }   // shakes it off with a blink and a smile
  }

  // ---- time --------------------------------------------------------------------------------

  /** Advance by dt seconds and return the picture to draw. */
  step(dt: number): Frame {
    const n = Math.max(1, Math.ceil(clamp(dt, 0, 0.1) / STEP - 1e-6)), h = clamp(dt, 0, 0.1) / n;
    for (let i = 0; i < n; i++) this.advance(h);
    this.compose();
    return this.frame;
  }

  private advance(dt: number) {
    this.t += dt;
    if (this.act) {
      this.act.t += dt;
      if (this.act.t > this.act.end) this.finish();
    } else if (!this.grab && this.t - this.active > this.rest) {
      if (this.nextAct === "chai") this.drink(); else this.scroll();
      this.nextAct = this.nextAct === "chai" ? "phone" : "chai";
    }
    this.breathe(dt);
    const aim = this.direct(dt);
    this.turnHead(aim, dt);
    this.moveEyes(aim, dt);
    this.moveFace(aim, dt);
    this.moveArms(dt);
  }

  /** Breathing in is quicker than breathing out, there is a short rest, and no two breaths are alike. */
  private breathe(dt: number) {
    const effort = this.act?.kind === "talk" || this.act?.kind === "wave" ? 1.25 : 1;
    this.breath = (this.breath + (dt / 4.2) * effort * (1 + 0.2 * drift(this.t * 0.11, this.seed + 1))) % 1;
  }
  private get chest() {
    const p = this.breath;
    return (p < 0.4 ? smooth(0, 0.4, p) : 1 - smooth(0.4, 0.88, p)) * (1 + 0.25 * drift(this.t * 0.06, this.seed + 2));
  }

  // ---- where he wants to look, and what the current activity asks for ------------------------

  private direct(dt: number) {
    const { t, cursor: c, act } = this;
    const a = { yaw: 0, pitch: 0, roll: 0, lead: 0, x: 0, y: 0, follow: 1, eyes: 0, eyeX: 0, eyeY: 0, lid: 0, wow: 0, hmm: 0, read: 0, mouth: "" as MouthShape | "", swing: 0, sip: 0, tilt: 0, nod: 0 };

    // Attention, not surveillance: a moving cursor is interesting, one that rests or never stops becomes less so.
    const idle = t - c.moved, moving = c.known && idle < 0.25;
    this.tired = clamp(this.tired + dt * (moving ? 1 / 10 : -1 / 5), 0, 1);
    const far = Math.hypot(c.x, c.y);
    const wish = !c.known ? 0 : (1 - 0.62 * smooth(2.6, 6.5, idle)) * (1 - 0.3 * this.tired) * (1 - 0.25 * smooth(1.2, 2.6, far));
    const attention = this.attention.to(wish, dt, wish > this.attention.x ? 6 : 1.7);

    // With nobody to look at he first comes to rest, and only then glances around now and then.
    const g = this.glance;
    if (attention > 0.42 || act || this.grab) g.next = Math.max(g.next, t + 3.2 + 1.4 * drift(t * 0.6, this.seed + 6));
    else if (t > g.next) {
      const side = this.random() < 0.5 ? -1 : 1;
      g.x = side * (0.2 + this.random() * 0.3); g.y = -0.08 + this.random() * 0.28 - (this.random() < 0.3 ? 0.25 : 0);
      g.until = t + 0.9 + this.random() * 1.3;
      g.next = t + 4.5 + this.random() * 5;
    }
    const looking = t < g.until && attention < 0.6 ? 1 - attention : 0;
    a.x = Math.atan(c.x) * attention + g.x * looking;
    a.y = Math.atan(c.y) * attention + g.y * looking;
    a.follow = 1 - 0.55 * looking;                                            // a short glance is mostly done with the eyes

    if (this.grab) {
      const pull = Math.hypot(this.pullX.x, this.pullY.x) / PULL;
      a.lead = 0.75; a.wow = 0.6 + 0.4 * smooth(0.05, 0.4, pull); a.mouth = "o"; a.lid = -0.1;
      a.eyes = 0.85; a.eyeX = soft((this.grab.x + this.pullX.x - 625) * 0.055, 13); a.eyeY = soft((this.grab.y + this.pullY.x - 405) * 0.035, 7);
      return a;
    }
    if (!act) {
      if (this.greet > 0) { this.greet -= dt; if (this.greet > 0.05) a.mouth = "e"; }
      return a;
    }
    const s = act.t;
    switch (act.kind) {
      case "wave": {
        a.lead = 0.55; a.yaw = 0.1; a.pitch = 0.05; a.roll = 1.7 * DEG;
        a.wow = 0.42 * smooth(0.1, 0.3, s) * (1 - smooth(1.1, 1.7, s));
        a.nod = 0.13 * bump(s, act.speech + 0.05, 0.34) - 0.1 * bump(s, act.speech + 0.42, 0.42);
        a.swing = s > 0.3 && s < act.end - 0.42 ? 1 : 0;
        break;
      }
      case "talk": {
        const u = s - act.speech, now = act.sounds.find((q) => u >= q.from && u < q.to);
        a.lead = 0.35; a.yaw = 0.07 * drift(t * 0.7, this.seed + 21); a.pitch = 0.04; a.roll = 1.2 * DEG * drift(t * 0.5, this.seed + 22);
        for (const q of act.sounds) if (q.word && q.from <= u && u < q.from + 0.5) a.nod -= (0.035 + 0.05 * Math.abs(drift(q.from * 3.1, this.seed + 23))) * bump(u, q.from, 0.36);
        a.wow = 0.28 * bump(s, 0, 0.9) + (now?.stop === "?" ? 0.4 : 0);
        if (now?.stop && this.blink.t > 0.8) this.blink.next = Math.min(this.blink.next, t);
        break;
      }
      case "think": {
        a.lead = 0.85; a.yaw = -0.13 + 0.05 * drift(t * 0.3, this.seed + 24); a.pitch = 0.16; a.roll = -1.6 * DEG; a.hmm = 1;
        a.eyes = 1; a.eyeX = -25 + 3 * drift(t * 0.9, this.seed + 25); a.eyeY = -9.5 + 2 * drift(t * 0.8, this.seed + 26);
        break;
      }
      case "phone": {
        const up = smooth(act.end - 0.5, act.end - 0.3, s), line = (s * 0.72 + act.beat) % 1;         // eyes leave the phone before it goes away
        a.lead = 0.95 * (1 - 0.7 * up); a.yaw = -0.22; a.pitch = -0.27; a.roll = -1.2 * DEG; a.read = smooth(0.15, 0.4, s) * (1 - up);
        a.eyes = smooth(0.12, 0.2, s) * (1 - up); a.eyeX = -13.5 + 1.8 * Math.floor(line * 4.4); a.eyeY = 9.5 + 0.8 * drift(t * 0.5, this.seed + 27);
        if (s > 1.5 + act.beat * 0.6 && s < 2.9 + act.beat * 0.6) { a.mouth = "e"; a.wow = 0.16; }     // reads something nice
        break;
      }
      case "chai": this.drinkChai(act, a); break;
    }
    return a;
  }

  /** hold, look at the cup, sip with closed eyes, lower it, enjoy; sometimes once more */
  private drinkChai(act: Act, a: ReturnType<Character["direct"]>) {
    const s = act.t, first = 1.15 + act.beat * 0.5, sipping = 1.5 + act.beat * 0.25, round = sipping + 1.5;
    const n = Math.min(act.sips - 1, Math.max(0, Math.floor((s - first) / round))), u = s - first - n * round;
    const up = u > 0 && u < sipping;
    a.lead = up ? 1 : 0.45; a.sip = up ? 1 : 0;
    a.yaw = up ? -0.45 : -0.16; a.pitch = up ? -0.25 : -0.1; a.roll = up ? 0 : -1 * DEG;
    if (s > 0.3 && u < -0.25) { a.eyes = 1; a.eyeX = -11; a.eyeY = 7.5; a.lid = 0.16; }                 // checks the cup first
    if (up) {
      a.mouth = "u"; a.lid = u > 0.22 && u < sipping - 0.08 ? 1 : 0.25;
      a.tilt = 0.17 * smooth(0.55, 1.05, u) * (1 - smooth(sipping - 0.3, sipping, u)); a.pitch += 0.14 * smooth(0.6, 1.05, u);
    } else if (u >= sipping && u < sipping + 1.1) { a.mouth = u > sipping + 0.3 ? "e" : ""; a.wow = 0.14; }
    if (u > sipping + 1.15 && n === act.sips - 1) act.end = Math.min(act.end, s);
  }

  // ---- body --------------------------------------------------------------------------------

  private turnHead(a: ReturnType<Character["direct"]>, dt: number) {
    const { t, seed, posture: p, stance } = this;
    // every so often he shifts his weight
    if (t > p.next) {
      p.next = t + 6 + this.random() * 9;
      const r = () => (this.random() + this.random() - 1) * 1.4;
      p.yaw = 0.1 * r(); p.pitch = 0.06 * r(); p.roll = 1.3 * DEG * r(); p.x = 7 * r();
    }
    stance.yaw.to(p.yaw, dt, 2.6); stance.pitch.to(p.pitch, dt, 2.3); stance.roll.to(p.roll, dt, 2.1); stance.x.to(p.x, dt, 1.9);
    const lead = this.lead.to(a.lead, dt, 6.5), free = 1 - 0.55 * lead;

    const seen = 0.84 * Math.tanh(1.95 * a.x) * a.follow, up = -0.58 * Math.tanh(1.9 * a.y) * a.follow;
    const yaw = mix(seen, a.yaw, lead) + free * (stance.yaw.x + 0.055 * drift(t * 0.31, seed + 3));
    const pitch = mix(up, a.pitch, lead) + a.nod + free * (stance.pitch.x + 0.045 * drift(t * 0.37, seed + 4));
    this.yaw.to(yaw, dt, 7.2);
    this.pitch.to(pitch, dt, a.nod ? 11 : 7.6);
    this.roll.to(a.roll * lead + free * (stance.roll.x + 0.55 * DEG * drift(t * 0.27, seed + 5)) + 1.1 * DEG * this.yaw.x, dt, 5.2);
    // the shoulders come along later and less
    this.leanX.to(5 * this.yaw.x + stance.x.x, dt, 3.4);
    this.twist.to(this.yaw.x, dt, 3);
  }

  private moveEyes(a: ReturnType<Character["direct"]>, dt: number) {
    const { t, dart } = this;
    // eyes are never perfectly still: tiny jumps between fixation points
    if (t > dart.next) {
      dart.next = t + 0.5 + this.random() ** 2 * 2.4;
      const big = this.random() < 0.2 ? 2.4 : 1;
      dart.x = (this.random() - 0.5) * 2.2 * big; dart.y = (this.random() - 0.5) * 1.3 * big;
    }
    // The head only covers part of the way, the eyes do the rest. While the head is still turning they are already there,
    // and when the head wanders they hold their target.
    const restX = EYE * Math.sin(clamp(a.x - this.yaw.x * TURN, -0.6, 0.6)), restY = EYE * Math.sin(clamp(a.y + this.pitch.x * NOD, -0.5, 0.5));
    const x = soft(restX, 15.5), y = soft(restY, 8.5);
    const wasX = this.eyeX.x;
    this.eyeX.to(mix(x, a.eyeX, a.eyes) + dart.x, dt, 30);
    this.eyeY.to(mix(y, a.eyeY, a.eyes) + dart.y, dt, 30);
    // big shifts of gaze often come with a blink
    if (Math.abs(this.eyeX.x - wasX) / dt > 170 && this.blink.t > 1.4 && this.random() < dt * 9) this.blink.next = t;
  }

  private moveFace(a: ReturnType<Character["direct"]>, dt: number) {
    const b = this.blink;
    b.t += dt;
    if (this.t > b.next && b.t > 0.34) {
      b.t = 0;
      b.next = this.t + (b.again ? 0.36 : 1.9 + this.random() ** 1.6 * 4.8);
      b.again = !b.again && this.random() < 0.13;
    }
    const gaze = this.eyeY.x * (1 - a.read);
    this.lid.to(a.lid >= 0.95 ? 1 : a.lid + (gaze > 0 ? 0.03 * gaze * (1 - smooth(0, 0.6, -this.pitch.x) * 0.7) : 0.02 * gaze), dt, 13);
    [a.wow, a.hmm, a.read].forEach((v, i) => this.looks[i].to(v, dt, v > this.looks[i].x ? 13 : 7.5));
    const act = this.act, u = act ? act.t - act.speech + LAG : -1, talks = !!act?.sounds.length && u > -0.1 && u < duration(act.sounds) + 0.1;
    if (talks) speak(act.sounds, u, this.spoken);
    this.lips.forEach((s, i) => s.to(talks ? this.spoken[i] : MOUTHS[i] === a.mouth ? 1 : 0, dt, talks ? 55 : a.mouth === "o" ? 19 : 12));
    this.sip.to(a.sip, dt, 6.6);
    this.tilt.to(a.tilt, dt, 9);
    this.swinging.to(a.swing, dt, 9);
    // letting go: a few soft wobbles
    const g = this.grab;
    this.pullX.to(g?.dx ?? 0, dt, g ? 24 : 19, g ? 0.95 : 0.27);
    this.pullY.to(g?.dy ?? 0, dt, g ? 24 : 19, g ? 0.95 : 0.27);
    if (g) { this.holdX.to(g.x, dt, 40); this.holdY.to(g.y, dt, 40); }
  }

  private moveArms(dt: number) {
    const kind = this.act?.kind;
    for (const n of ["wave", "chai", "phone", "think"] as ArmName[]) {
      // chai, phone and thinking use the same arm: one has to leave before the next can come
      const blocked = LEFT.includes(n) && LEFT.some((o) => o !== n && this.show[o].x > 0.22);
      const on = kind === n && !blocked && !(n === "wave" && this.act!.t > this.act!.end - 0.3);
      const hurry = LEFT.includes(n) && kind !== n && !!kind;
      this.show[n].to(on ? 1 : 0, dt, on ? 8.4 : hurry ? 11 : 7.4, on ? 0.86 : 1);
    }
    this.raise[0].to(Math.max(this.show.chai.x * (0.7 + 0.5 * this.sip.x), this.show.phone.x * 0.7, this.show.think.x), dt, 8);
    this.raise[1].to(this.show.wave.x, dt, 8);
    this.swingT = this.show.wave.x > 0.02 ? this.swingT + dt * (this.act?.kind === "wave" ? 1 / this.act.beat : 1) : 0;
    // a finger that taps, a thumb that scrolls
    const s = this.act?.t ?? 0, beat = kind === "think" ? smooth(0.6, 1, Math.sin(s * 5.4)) * (s % 3.4 > 2.2 ? 1 : 0) : kind === "phone" ? smooth(0.72, 1, drift(s * 1.7, this.seed + 8)) : 0;
    this.tap.to(beat, dt, 26);
  }

  // ---- numbers for the picture ---------------------------------------------------------------

  private compose() {
    const f = this.frame, { t, yaw, pitch, chest } = this, px = this.pullX.x, py = this.pullY.x;
    const lever = (px * (800 - this.holdY.x) + py * (this.holdX.x - 630)) / 90000;
    f.time = t;
    f.yaw = clamp(yaw.x, -1, 1);
    f.pitch = clamp(pitch.x - 0.008 * Math.min(4, yaw.v * yaw.v) + 0.014 * chest, -0.85, 0.8);
    f.roll = this.roll.x - 0.0085 * yaw.v + soft(lever * 0.09, 0.07);
    f.headX = 4 * yaw.x + 0.35 * (this.leanX.x - 5 * yaw.x) + px * 0.1;
    f.headY = -1.6 * chest + 2.2 * Math.abs(this.roll.x) * 20 * 0.1 + py * 0.08;
    f.breath = chest;
    f.bodyX = this.leanX.x + px * 0.03;
    f.bodyY = 0;
    f.shrugL = -1.8 * this.twist.x + 7 * this.raise[0].x;
    f.shrugR = 1.8 * this.twist.x + 9 * this.raise[1].x;
    f.gazeX = this.eyeX.x;
    f.gazeY = this.eyeY.x;

    const b = this.blink.t, shut = b < 0.08 ? smooth(0, 0.08, b) : 1 - smooth(0.105, 0.29, b);
    f.lidUp = mix(clamp(this.lid.x, -0.3, 1), 1, shut);
    f.lidLo = Math.max(clamp(this.lid.x, 0, 1), shut);
    this.looks.forEach((s, i) => { f.looks[i] = clamp(s.x, 0, 1); });

    let sum = 0;
    for (let i = 0; i < MOUTHS.length; i++) sum += f.mouth[i] = clamp(this.lips[i].x, 0, 1);
    if (sum > 1) for (let i = 0; i < MOUTHS.length; i++) f.mouth[i] /= sum;

    f.tugX = this.holdX.x; f.tugY = this.holdY.x; f.tugDX = px; f.tugDY = py;
    this.composeArms(f);
  }

  private composeArms(f: Frame) {
    const { pose, show, sip, tap, t, seed } = this, body = { x: f.bodyX, y: f.bodyY - 2.5 * f.breath };
    const live = 0.6 * DEG * drift(t * 0.55, seed + 9);
    const w = this.swinging.x, q = this.swingT * 2 * Math.PI * 2.05 - 2.1;
    Object.assign(pose.wave, { swing: (2.3 * Math.sin(q) * w + 0.6 * w) * DEG + live, wrist: (-5.5 * w - 8.5 * Math.sin(q - 0.75) * w) * DEG });
    // the cup stays on his lips and the finger on his chin, whatever the head does
    const lips = this.lipsAt(f.yaw, f.pitch), at = this.lipsAt(-0.45, -0.25), s = clamp(sip.x, 0, 1);
    Object.assign(pose.chai, { sip: sip.x, tilt: this.tilt.x, swing: live * (1 - s), wrist: 0, dx: s * (lips[0] - at[0] + f.headX), dy: s * (lips[1] - at[1] + f.headY - 9) });
    Object.assign(pose.phone, { swing: live, wrist: -1.6 * DEG * tap.x, dy: -2 * tap.x });
    const chin = this.chinAt(f.yaw, f.pitch), k = smooth(0.6, 1, show.think.x);
    Object.assign(pose.think, { swing: 0, wrist: 2.2 * DEG * tap.x, dx: k * (chin[0] + f.headX * 0.9), dy: k * (chin[1] + f.headY) });

    const visible = (Object.keys(show) as ArmName[]).filter((n) => show[n].x > 0.02).sort((a, b) => show[b].x - show[a].x).slice(0, 2);
    f.arms.forEach((arm: ArmFrame, i) => {
      const n = visible[i];
      if (!n) { arm.name = null; return; }
      const p = pose[n] as ArmPose & { dx?: number; dy?: number };
      p.show = show[n].x; p.x = body.x + (p.dx ?? 0); p.y = body.y + (p.dy ?? 0);
      poseArm(this.rig, n, p, arm);
      arm.rim = n === "chai" ? 1 - smooth(0.1, 0.9, sip.x) : 0;
      arm.steam = n === "chai" ? smooth(0.6, 1, p.show) * (1 - 0.55 * s) : 0;
    });
  }
}

/** smooth hill between t = from and from + length, 0 outside */
const bump = (t: number, from: number, length: number) => {
  const u = (t - from) / length;
  return u <= 0 || u >= 1 ? 0 : (16 * u * u * (1 - u) * (1 - u));
};

/** How far a point of the resting face travels when the head turns. */
function follower(rig: Rig, x: number, y: number) {
  const near = (list: number[], v: number) => list.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(list[b] - v) ? i : b), 0);
  const i = (near(rig.head.y, y) * rig.head.x.length + near(rig.head.x, x)) * 2, { R, L, U, D } = rig.head.d;
  const q = (a: Float32Array, b: Float32Array, k: number, v: number) => ((a[i + k] - b[i + k]) / 2) * v + ((a[i + k] + b[i + k]) / 2) * v * v;
  return (yaw: number, pitch: number): [number, number] => [q(R, L, 0, yaw) + q(U, D, 0, pitch), q(R, L, 1, yaw) + q(U, D, 1, pitch)];
}
