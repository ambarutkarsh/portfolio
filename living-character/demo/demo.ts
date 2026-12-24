/** A page to try him on: the same code and the same files as on the site, without the site. */
import { Stage } from "../install/src/components/hero/character/stage";

const $ = (id: string) => document.getElementById(id)!;
const host = $("him"), still = $("still"), hint = $("hint");

// the site serves his files from /character/rig/, here they lie next to the page
const load = window.fetch.bind(window);
window.fetch = (input, init) => load(typeof input === "string" ? input.replace(/^\/character\//, "") : input, init);

// a moving cursor makes him put the cup away; after a button he may finish first
let undisturbed = 0;
for (const type of ["pointermove", "pointerenter"]) window.addEventListener(type, (e) => { if (performance.now() < undisturbed) e.stopImmediatePropagation(); }, true);

let stage: Stage | null = null, answer = 0;

function start() {
  const mine = (stage = new Stage(host, {
    label: "Ambar Utkarsh",
    onReady: () => { still.style.visibility = "hidden"; },
    onFail: () => { still.style.visibility = ""; $("fps").textContent = "no WebGL here, so visitors would see this still picture"; },
    onPulled: () => undefined,
    hold: () => false,
  }));
  new IntersectionObserver(([entry]) => mine.setVisible(entry.isIntersecting)).observe(host);
  requestAnimationFrame(count);
}

const actions: Record<string, { modes: string[]; seconds: number; run(): void }> = {
  hello: { modes: ["wave"], seconds: 0, run: () => stage?.character?.hello() },
  chai: { modes: ["chai"], seconds: 9, run: () => stage?.character?.drink() },
  phone: { modes: ["phone"], seconds: 6, run: () => stage?.character?.scroll() },
  answer: {
    modes: ["think", "talk"], seconds: 0,
    run: () => {
      stage?.character?.think();
      answer = window.setTimeout(() => { if (stage?.character?.mode === "think") stage.character.say("Good question. Let me show you how I solved it."); }, 2600);
    },
  },
};
for (const [id, action] of Object.entries(actions)) $(id).addEventListener("click", () => {
  if (!stage) begin();
  window.clearTimeout(answer);
  undisturbed = performance.now() + action.seconds * 1000;
  action.run();
});

// frame rate of this screen while he is moving
let last = 0, since = 0, frames = 0, longest = 0;
function count(now: number) {
  if (last && now - last < 1000) { frames++; longest = Math.max(longest, now - last); } else { since = now; frames = longest = 0; }
  last = now;
  if (now - since >= 1000 && frames) {
    if (still.style.visibility === "hidden") $("fps").textContent = `${Math.round((frames * 1000) / (now - since))} frames per second, longest gap ${Math.round(longest)} ms`;
    since = now;
    frames = longest = 0;
  }
  const mode = stage?.character?.mode ?? "idle";
  for (const id in actions) $(id).setAttribute("aria-pressed", String(actions[id].modes.includes(mode)));
  requestAnimationFrame(count);
}

function begin() {
  hint.textContent = window.matchMedia("(hover: hover)").matches
    ? "Move the cursor around him. Click his shirt, pull his face, or leave him alone for 12 seconds."
    : "Tap his shirt, pull his face sideways, or leave him alone for 12 seconds.";
  start();
}

if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  hint.textContent = "Your device asks for less motion, so visitors like you see this still picture. Any button lets him move here.";
  $("fps").textContent = "standing still";
} else begin();
