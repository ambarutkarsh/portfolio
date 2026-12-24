import { smooth } from "./motion";
import { MOUTHS, type MouthShape } from "./rig";

/** Same tempo as the rest of the site (characterPlayer.ts): a letter lasts one tick, a gap two, the end of a sentence four. */
export const TICK = 1 / 12;

const LETTERS: Record<string, MouthShape | null> = {
  A: "a", B: null, C: "s", D: "t", E: "e", F: "e", G: "t", H: "a", I: "e", J: "s", K: "t", L: "l", M: null,
  N: "t", O: "o", P: null, Q: "w", R: "r", S: "s", T: "t", U: "u", V: "e", W: "w", X: "s", Y: "e", Z: "s",
};

export interface Sound {
  /** null = lips closed */
  mouth: number | null;
  from: number;
  to: number;
  /** first sound of a word */
  word: boolean;
  /** pause at the end of a sentence; "?" keeps the brows up */
  stop: "" | "." | "?";
}

export function sounds(text: string, ticksPerLetter = 1): Sound[] {
  const out: Sound[] = [];
  let t = 0, inWord = false;
  for (const ch of text.toUpperCase()) {
    const letter = ch in LETTERS, stop = ".!?".includes(ch), shape = LETTERS[ch];
    const ticks = letter ? ticksPerLetter : stop ? 4 : 2;
    out.push({ mouth: shape ? MOUTHS.indexOf(shape) : null, from: t, to: t + ticks * TICK, word: letter && !inWord, stop: stop ? (ch === "?" ? "?" : ".") : "" });
    inWord = letter;
    t += ticks * TICK;
  }
  return out;
}

export const duration = (list: Sound[]) => (list.length ? list[list.length - 1].to : 0);

const BLUR = 0.045;
/**
 * Mouth shares at time t. Neighbouring sounds melt into each other like they do in real speech,
 * so the lips never flip from one drawing to the next.
 */
export function speak(list: Sound[], t: number, out: Float32Array) {
  out.fill(0);
  for (const s of list) {
    if (s.to + BLUR < t) continue;
    if (s.from - BLUR > t) break;
    if (s.mouth !== null) out[s.mouth] += smooth(-BLUR, BLUR, t - s.from) - smooth(-BLUR, BLUR, t - s.to);
  }
}
