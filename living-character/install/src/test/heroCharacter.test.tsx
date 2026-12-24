import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import HeroCharacter from "@/components/hero/HeroCharacter";
import { estimateSpeechDurationMs } from "@/components/hero/characterPlayer";
import { Character } from "@/components/hero/character/behaviour";
import { restFrame, type Frame } from "@/components/hero/character/renderer";
import { MOUTHS, parseRig } from "@/components/hero/character/rig";
import { duration, sounds } from "@/components/hero/character/speech";

const rig = parseRig(JSON.parse(readFileSync(resolve("public/character/rig/rig.json"), "utf8")));
/** repeatable randomness, 0..1 */
const dice = (seed: number) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
/** head and body of a frame, everything roughly in -1..1 */
const posture = (f: Frame) => [f.yaw, f.pitch, f.roll * 10, f.headX / 10, f.headY / 10, f.bodyX / 10];
const run = (him: Character, seconds: number) => { for (let i = 0; i < seconds * 60; i++) him.step(1 / 60); return him; };
const arms = (him: Character) => him.frame.arms.map((a) => a.name).filter(Boolean);

describe("hero character movement", () => {
  it("starts in exactly the pose of the still picture, so the swap cannot be seen", () => {
    expect(new Character(rig, dice(1)).frame).toEqual(restFrame());
  });

  it("moves the same at every refresh rate", () => {
    const play = (rate: number) => {
      const him = new Character(rig, dice(3)), seen: number[][] = [];
      const script: Record<number, () => void> = { 0.5: () => him.lookAt(-1.3, 0.2), 2: () => him.lookAt(0.9, -0.4), 3: () => him.hello(), 6: () => him.lookAway() };
      for (let half = 0; half < 18; half++) {
        script[half / 2]?.();
        for (let i = 0; i < rate / 2; i++) him.step(1 / rate);
        seen.push(posture(him.frame));
      }
      return seen;
    };
    const at60 = play(60);
    for (const rate of [30, 120, 144, 240]) {
      play(rate).forEach((values, half) => values.forEach((v, i) => expect(Math.abs(v - at60[half][i])).toBeLessThan(0.05)));
    }
  });

  it("never jumps, never breaks and never leaves the drawn poses, whatever happens", () => {
    for (let seed = 1; seed <= 8; seed++) {
      const him = new Character(rig, dice(seed)), r = dice(seed + 100);
      const events = [
        () => him.lookAt((r() - 0.5) * 5, (r() - 0.5) * 3), () => him.lookAway(), () => him.notice(), () => him.hello(),
        () => him.say("Nice to meet you! Ok?"), () => him.think(), () => him.finish(), () => him.release(),
        () => { him.hold(400 + r() * 450, 300 + r() * 400); him.pull((r() - 0.5) * 600, (r() - 0.5) * 600); },
      ];
      let last = posture(him.frame), speed = last.map(() => 0);
      for (let i = 0; i < 30 * 60; i++) {
        if (r() < 0.025) events[Math.floor(r() * events.length)]();
        const f = him.step(1 / 60), now = posture(f), v = now.map((x, k) => x - last[k]);
        now.forEach((x) => expect(Number.isFinite(x)).toBe(true));
        v.slice(0, 2).forEach((x, k) => expect(Math.abs(x - speed[k])).toBeLessThan(0.02));     // no kink in the head movement
        expect(Math.abs(f.yaw)).toBeLessThanOrEqual(1);
        expect(f.pitch).toBeGreaterThanOrEqual(-0.85);
        expect(f.pitch).toBeLessThanOrEqual(0.8);
        expect(f.mouth.reduce((a, b) => a + b, 0)).toBeLessThan(1.0001);
        last = now; speed = v;
      }
    }
  });
});

describe("hero character behaviour", () => {
  it("looks towards the cursor, and comes to rest when it is gone before he looks anywhere else", () => {
    for (let seed = 1; seed <= 25; seed++) {
      const him = new Character(rig, dice(seed));
      him.lookAt(1.2, 0);
      expect(run(him, 1.5).frame.yaw).toBeGreaterThan(0.5);
      him.lookAway();
      expect(Math.abs(run(him, 3.2).frame.yaw)).toBeLessThan(0.25);
    }
  });

  it("drinks chai when left alone, then looks at his phone, and stops for a visitor", () => {
    const him = run(new Character(rig, dice(7)), 11.5);
    expect(him.mode).toBe("idle");
    expect(run(him, 1.5).mode).toBe("chai");
    expect(arms(him)).toEqual(["chai"]);
    him.notice();
    expect(him.mode).toBe("idle");
    expect(arms(run(him, 1.5))).toEqual([]);
    expect(run(him, 16).mode).toBe("phone");
  });

  it("takes the cup from his lips before he says hi", () => {
    const him = new Character(rig, dice(8));
    him.drink();
    run(him, 2.2).say("Hi");
    let spoke = 0;
    for (let i = 1; i < 90 && !spoke; i++) if (him.step(1 / 60).mouth[MOUTHS.indexOf("a")] > 0.5) spoke = i / 60;
    expect(spoke).toBeGreaterThan(0.4);
    expect(spoke).toBeLessThan(0.8);
    expect(run(him, 1).mode).toBe("idle");
  });

  it("waves and says hello, then comes back by himself", () => {
    const him = new Character(rig, dice(9)), said = new Set<string>();
    him.hello();
    for (let i = 0; i < 120; i++) { him.step(1 / 60); said.add(him.mouth); }
    expect(him.mode).toBe("wave");
    expect(arms(him)).toEqual(["wave"]);
    expect([...said]).toEqual(expect.arrayContaining(["a", "e", "l", "o"]));
    expect(run(him, 2).mode).toBe("idle");
    expect(arms(him)).toEqual([]);
  });

  it("says O while his face is pulled, within limits, and springs back", () => {
    const him = new Character(rig, dice(11));
    him.hold(810, 640);
    him.pull(2000, 0);
    const { frame } = run(him, 1);
    expect(him.mode).toBe("tug");
    expect(frame.mouth[MOUTHS.indexOf("o")]).toBeGreaterThan(0.9);
    expect(frame.tugDX).toBeGreaterThan(120);
    expect(frame.tugDX).toBeLessThan(200);
    him.release();
    expect(Math.abs(run(him, 2).frame.tugDX)).toBeLessThan(1);
  });

  it("thinks until told otherwise and speaks as long as the chat expects", () => {
    const him = new Character(rig, dice(13)), text = "Hello there! How are you?";
    him.think();
    expect(run(him, 30).mode).toBe("think");
    him.finish();
    expect(him.mode).toBe("idle");
    expect(Math.abs(duration(sounds(text)) * 1000 + 450 - estimateSpeechDurationMs(text))).toBeLessThan(2);
  });
});

describe("HeroCharacter without WebGL", () => {
  beforeEach(() => {
    const Observer = class { observe() {} unobserve() {} disconnect() {} };
    vi.stubGlobal("IntersectionObserver", Observer);
    vi.stubGlobal("ResizeObserver", Observer);
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

  it("keeps showing the still picture and ignores chat events", async () => {
    const { unmount } = render(<HeroCharacter />);
    await act(async () => { for (const name of ["thinking", "talking", "idle"]) window.dispatchEvent(new CustomEvent("ambar-chat-" + name)); window.dispatchEvent(new CustomEvent("ambar-hero-hi")); });
    expect(screen.getByAltText("Ambar Utkarsh")).toHaveAttribute("src", "/character/rig/still.webp");
    unmount();
    expect(document.querySelector("canvas")).toBeNull();
  });

  it("does not animate at all when the visitor prefers reduced motion", () => {
    vi.spyOn(window, "matchMedia").mockReturnValue({ matches: true, addEventListener: () => {}, removeEventListener: () => {} } as unknown as MediaQueryList);
    render(<HeroCharacter />);
    expect(screen.getByAltText("Ambar Utkarsh")).toBeInTheDocument();
    expect(document.querySelector("canvas")).toBeNull();
    expect(screen.queryByText("Pull my face")).toBeNull();
  });
});
