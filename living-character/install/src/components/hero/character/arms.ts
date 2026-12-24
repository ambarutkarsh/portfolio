/**
 * The four arms the artist drew, as two-bone puppets: forearm (sleeve and cuff) and hand.
 * Each arm is exactly the drawing while its pose is neutral; it enters from below the picture.
 */
import type { Rig } from "./rig";

export type ArmName = "wave" | "chai" | "phone" | "think";

/** x' = a x + c y + e,  y' = b x + d y + f */
export type Affine = [number, number, number, number, number, number];

export interface ArmPose {
  /** 0 hidden below the picture .. 1 in place */
  show: number;
  /** forearm rotation around the elbow, radians, clockwise positive */
  swing: number;
  /** extra hand rotation around the wrist */
  wrist: number;
  /** small shift of the whole arm in px */
  x: number;
  y: number;
  /** chai only: 0 holding .. 1 at the lips */
  sip: number;
  /** chai only: tilt of the cup around the lips */
  tilt: number;
}

export interface ArmFrame {
  name: ArmName | null;
  fore: Affine;
  hand: Affine;
  shadow: number;
  /** chai: how much of the cup is seen from above, 1 while holding */
  rim: number;
  steam: number;
}

interface ArmRig {
  wrist: [number, number];
  /** off-screen */
  elbow: [number, number];
  /** where it waits: shift and rotation of the whole arm */
  away: [number, number, number];
}

export const ARMS: Record<ArmName, ArmRig> = {
  wave: { wrist: [1052, 892], elbow: [1140, 1560], away: [40, 880, 0.34] },
  chai: { wrist: [296, 938], elbow: [40, 1450], away: [-120, 520, -0.1] },
  phone: { wrist: [214, 1124], elbow: [60, 1560], away: [-110, 620, -0.2] },
  think: { wrist: [372, 1036], elbow: [120, 1500], away: [-170, 680, -0.32] },
};

/** weight of the hand bone at a point: 0 on the cuff, 1 from the heel of the hand onwards */
export function handWeight(name: ArmName, x: number, y: number) {
  const { wrist: w, elbow: e } = ARMS[name];
  const ux = w[0] - e[0], uy = w[1] - e[1], l = Math.hypot(ux, uy);
  const t = Math.min(1, Math.max(0, (((x - w[0]) * ux + (y - w[1]) * uy) / l + 16) / 100));
  return t * t * (3 - 2 * t);
}

const rotate = (r: number, px: number, py: number, dx = 0, dy = 0, s = 1): Affine => {
  const c = Math.cos(r) * s, n = Math.sin(r) * s;
  return [c, n, -n, c, px - c * px + n * py + dx, py - n * px - c * py + dy];
};
/** apply b first, then a */
const mul = (a: Affine, b: Affine): Affine => [
  a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],
  a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
  a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5],
];

const CUP: [number, number] = [515, 700];
const LIPS: [number, number] = [604, 612];

/** The chai arm uses the sipping drawing throughout; this carries it back to where the holding drawing has it. */
function chaiCarry(rig: Rig, sip: number, tilt: number): Affine {
  const [[a, , e], [b, , f]] = rig.chai.sim;
  const angle = Math.atan2(b, a), s = Math.hypot(a, b), back = 1 - sip;
  // cup centre in the holding drawing (inverse of the similarity)
  const dx = CUP[0] - e, dy = CUP[1] - f, k = 1 / (s * s);
  const hx = (a * dx + b * dy) * k, hy = (-b * dx + a * dy) * k;
  const lift = Math.sin(Math.PI * Math.min(1, Math.max(0, sip))) * 26;      // the hand travels on a small arc
  const m = rotate(-angle * back, CUP[0], CUP[1], (hx - CUP[0]) * back - lift * 0.7, (hy - CUP[1]) * back - lift * 0.3, 1 + (1 / s - 1) * back);
  return tilt ? mul(rotate(tilt, LIPS[0], LIPS[1]), m) : m;
}

/** Fill `out` with the bone transforms for a pose. */
export function poseArm(rig: Rig, name: ArmName, p: ArmPose, out: ArmFrame) {
  const { wrist, elbow, away } = ARMS[name], hid = 1 - p.show;
  let fore = rotate(p.swing + away[2] * hid, elbow[0], elbow[1], p.x + away[0] * hid, p.y + away[1] * hid);
  if (name === "chai") fore = mul(fore, chaiCarry(rig, p.sip, p.tilt));
  out.name = name;
  out.fore = fore;
  out.hand = p.wrist ? mul(fore, rotate(p.wrist, wrist[0], wrist[1])) : fore;
  out.shadow = Math.min(1, Math.max(0, (p.show - 0.35) / 0.65));
}
