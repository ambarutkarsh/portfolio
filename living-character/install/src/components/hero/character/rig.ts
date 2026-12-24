/**
 * Rig data written by the art pipeline (living-character/pipeline) and its decoder.
 *
 * All coordinates are pixels of the original 1254 x 1254 drawings. The resting pose is the
 * reference space; every other drawn pose is a displacement of the same mesh.
 */

/** The artist's side views: right, left, up, down (as seen on screen). */
export type PoseKey = "R" | "L" | "U" | "D";
/** C is the resting front view. */
export type DrawnPose = "C" | PoseKey;
export const SIDES: PoseKey[] = ["R", "L", "U", "D"];

/** Drawn mouth pictures. The closed smile is part of the face itself. */
export const MOUTHS = ["a", "e", "l", "t", "s", "r", "w", "u", "o"] as const;
export type MouthShape = (typeof MOUTHS)[number];
/** Drawn looks of the upper face: surprised, thoughtful (one brow up), reading (lids lowered). */
export const LOOKS = ["wow", "hmm", "read"] as const;

export interface Sprite {
  /** atlas rect in px */
  x: number; y: number; w: number; h: number;
  /** drawing-space box: x0, y0, x1, y1 */
  box: [number, number, number, number];
}

export interface Mesh {
  x: number[];
  y: number[];
  /** interleaved x/y displacement per vertex for each side view */
  d: Record<PoseKey, Float32Array>;
}

/** A displacement field that only covers some columns and rows of the head mesh. */
export interface Zone {
  /** first column, first row, end column, end row */
  z: [number, number, number, number];
  d: Float32Array;
}

export interface EyeRig {
  iris: [number, number];
  mid: [number, number];
  d: Record<PoseKey, [number, number]>;
  w: Record<PoseKey, number>;
}

export type Quad = [number, number][];

export interface Rig {
  size: number;
  atlas: number;
  /** file name, first atlas row, number of rows */
  files: [string, number, number][];
  sprites: Record<string, Sprite>;
  head: Mesh & { /** distance to that drawing's outline in half px, positive inside */ outline: Record<DrawnPose, Float32Array> };
  glass: Mesh;
  /** eyelid closing: vertical travel of the listed head vertices for a fully closed eye, per drawn pose */
  lids: { idx: Uint16Array; up: Record<DrawnPose, Float32Array>; lo: Record<DrawnPose, Float32Array> };
  temples: { l: Record<DrawnPose, Quad>; r: Record<DrawnPose, Quad> };
  eyes: [EyeRig, EyeRig];
  mouths: Record<MouthShape, Zone>;
  looks: Record<(typeof LOOKS)[number], Zone>;
  chai: {
    /** similarity that carries the arm of the "holding" drawing onto the "sipping" drawing */
    sim: [[number, number, number], [number, number, number]];
    /** strip mesh of the cup's rim: picture position, place while holding, place while sipping */
    rim: { n: number; uv: Quad; a: Quad; b: Quad };
  };
}

/** Text -> integers. One character per value holds the 2D prediction residual; "~" escapes the rare large ones. */
export function decode(text: string, nx = 0): Int32Array {
  const out = new Int32Array(text.length);
  let n = 0;
  for (let i = 0; i < text.length; i++, n++) {
    let r = text.charCodeAt(i) - 79;
    if (r === 47) {
      r = ((text.charCodeAt(i + 1) - 40) * 50 + (text.charCodeAt(i + 2) - 40)) * 50 + (text.charCodeAt(i + 3) - 40) - 32768;
      i += 3;
    }
    const left = nx ? n % nx > 0 : n > 0;
    const up = nx > 0 && n >= nx;
    out[n] = r + (left ? out[n - 1] : 0) + (up ? out[n - nx] : 0) - (left && up ? out[n - nx - 1] : 0);
  }
  return out.subarray(0, n);
}

/** quarter-pixel integers -> px */
const px = (text: string, nx = 0) => Float32Array.from(decode(text, nx), (v) => v / 4);

function pair([a, b]: [string, string], nx: number) {
  const x = px(a, nx), y = px(b, nx), out = new Float32Array(x.length * 2);
  for (let i = 0; i < x.length; i++) { out[i * 2] = x[i]; out[i * 2 + 1] = y[i]; }
  return out;
}

const mapValues = <A, B>(o: Record<string, A>, f: (v: A) => B) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, f(v)]));

/* eslint-disable @typescript-eslint/no-explicit-any -- the JSON is generated together with this decoder */
export function parseRig(j: any): Rig {
  const mesh = (m: any) => ({ x: m.x, y: m.y, d: mapValues(m.d, (d: any) => pair(d, m.x.length)) });
  const zone = ({ z, d }: any): Zone => ({ z, d: pair(d, z[2] - z[0]) });
  return {
    ...j,
    sprites: mapValues(j.sprites, ([x, y, w, h, x0, y0, x1, y1]: any): Sprite => ({ x, y, w, h, box: [x0, y0, x1, y1] })),
    head: { ...mesh(j.head), outline: mapValues(j.head.outline, (t: any) => Float32Array.from(decode(t, j.head.x.length))) },
    glass: mesh(j.glass),
    lids: { idx: Uint16Array.from(decode(j.lids.idx)), up: mapValues(j.lids.up, (t: any) => px(t)), lo: mapValues(j.lids.lo, (t: any) => px(t)) },
    mouths: mapValues(j.mouths, zone),
    looks: mapValues(j.looks, zone),
  } as Rig;
}
