# Living character

The hero character of ambarutkarsh.com, redrawn sixty times a second instead of played back from a sprite sheet.
He follows the cursor with eyes and head, breathes, blinks, drinks chai or checks his phone when nobody does
anything, waves and says hello, and says "O" when his face is pulled.

Everything he shows comes from the original drawings. No new packages, one component replaced, nothing else on the
site changes.

| Folder | What it is |
| --- | --- |
| `install/` | The files for the site. Copy this folder over the project and he is installed. |
| `demo/` | A page to try him on without the site. |
| `check.py` | Tries him on the finished page like a visitor on a computer and a phone, prints what works and takes photos. |
| `pipeline/` | Turns the drawings into the files in `install/public/character/rig`. Only needed when the art changes. |

This repository does not contain the source of the live site. That is a Lovable project, so installing means
bringing `install/` into that project.

## Try him first

```bash
npm install
```

```bash
npm run demo
```

Then open http://localhost:4173. The page also shows the frame rate your screen reaches.

## Install

Done: he has been live since December 24, 2026 (Lovable commit `4927843`). The steps are here for the next time, for
example after a change to `install/`. `python check.py https://ambarutkarsh.com/ photos` tries him on the live site.

Newer than that version: only one "Hi" at a time (before, the chat button said it together with him), and "Pull my face"
no longer lies under the page's "Scroll" hint. Both need the matching edits in step 3.

Nothing below changes the live site before step 5. Lovable keeps serving the published version until you publish again.

1. In Lovable open **History** and bookmark the version with the **Published** badge. That is the way back.
2. Bring in the content of `install/`, next to the live version. Two ways:

   **In a Lovable [draft](https://docs.lovable.dev/features/drafts)**, a separate copy with its own preview. Start one
   and send this message. Lovable's agent does the copying and runs the checks.

   ```text
   Copy files into this project. Do not write, improve or reformat any of them yourself.

   git clone --depth 1 --branch claude/modest-ptolemy-4ce3y8 https://github.com/ambarutkarsh/portfolio /tmp/character
   cp -R /tmp/character/living-character/install/. .

   If you cannot download them, stop and tell me. Afterwards the files in public/character/rig must have exactly these
   sizes in bytes: face.webp 460224, extras.webp 263724, rig.json 225131, still.webp 59624, shadow.webp 2952.
   Then do step 3 of the section "Install" in /tmp/character/living-character/README.md and run the tests.
   Change nothing else.
   ```

   **In Git**, if the project is [synced](https://docs.lovable.dev/integrations/git-sync-overview): on a new branch of
   that repository, and checked on your computer before you merge.

   ```bash
   cp -R install/. /path/to/the/project/
   ```

   Either way one existing file is overwritten, `src/components/hero/HeroCharacter.tsx`. Everything else is new: five
   files in `public/character/rig/`, the folder `src/components/hero/character/` and, in `src/test/`,
   `heroCharacter.test.tsx` and `greeting.test.tsx`.
   Keep the old files in `public/character/` and `characterPlayer.ts`: the small chat avatar and the intro still use them.
3. Three small edits in files of the page itself.

   `ChatbotWidget.tsx`, where it greets after 20 seconds without activity: ask him first. He cancels the event when he
   says it himself, and only if he does not may the chat button show its own greeting.

   ```ts
   const heroSaysHi = !window.dispatchEvent(new CustomEvent("ambar-hero-hi", { cancelable: true }));
   ```

   `HeroSection.tsx`, the "Scroll" hint: on one line, from `lg` up at `bottom-14`. "Pull my face" is above it there.

   `AGENTS.md`: replace the rule about the home hero character, otherwise the next AI edit may undo this:

   > The home hero character is a WebGL rig: code in `src/components/hero/character/`, data in `public/character/rig/`
   > (generated, never edit by hand). `HeroCharacter.tsx` only connects him to the page. The events
   > `ambar-chat-thinking`, `ambar-chat-talking`, `ambar-chat-idle` and `ambar-hero-hi` drive his state. The small chat
   > avatar and the intro still use `public/character/manifest.json`, `transitions.json` and `rest.webp`.
4. Check the preview, on a computer and on a phone:
   - types, tests and build pass (`npx tsc --noEmit -p tsconfig.app.json`, `npx vitest run`, `npm run build`)
   - he follows the cursor, also diagonally, and comes back to rest when it leaves the window
   - clicking his shirt: he waves; pulling his face: it stretches with an "O" and springs back
   - 12 seconds without any activity: chai; the next time the phone; moving the mouse ends it
   - 20 seconds: he says "Hi", and the chat button only does when he is not on the screen or cannot move
   - open the chat and ask something: he thinks, then talks
   - light and dark theme; with "reduce motion" switched on he is a still picture

   `python check.py http://localhost:8080/ photos` tries most of this by itself. It changes nothing in the project, is
   not counted as a visit and asks no AI. Lovable's agent can run it too.
5. Accept the draft or merge the branch, then **Publish**.

**Way back:** History → the bookmarked version → **Revert to this version** → **Publish**.

## How he works

| File | Task |
| --- | --- |
| `HeroCharacter.tsx` | React: place on the page, chat events, reduced motion, still picture |
| `character/stage.ts` | canvas, loading, clock, pointer and touch |
| `character/behaviour.ts` | what he does and why; no DOM, so it can be tested |
| `character/motion.ts` | springs and noise, independent of the frame rate |
| `character/speech.ts` | text to mouth shapes |
| `character/arms.ts` | how the four drawn arms are posed |
| `character/renderer.ts`, `shaders.ts` | WebGL drawing |
| `character/rig.ts` | reads `rig.json` |

**Head.** The five drawn head poses (front, left, right, up, down) were matched point by point. A mesh of the resting
head moves between them, so every angle in between and every diagonal exists, with the artist's own shapes at the ends.
Glasses, eyes, lids, mouth and hair are separate layers and keep their depth while he turns.

**Movement.** Decisions only change targets, and every target is reached through a damped spring. Anything can
therefore be interrupted at any moment without a jump. Eyes go first, the head follows, the body last. He looks at the
cursor when it moves and loses interest when it rests or never stops. When it is gone he comes to rest first and only
then glances around. He never stands completely still.

**First paint.** `still.webp` is the renderer's own first frame. It is there before any script runs, the animation
takes over on the same pixels, and it stays whenever WebGL, a file or the graphics driver fails.

### Tuning

| What | Where |
| --- | --- |
| seconds before chai or phone | `BORED` in `behaviour.ts` |
| how far his face stretches | `PULL` in `behaviour.ts` |
| how much the cursor interests him | `wish` in `direct()`, `behaviour.ts` |
| how far and how quickly the head follows it | `seen`, `up` and the two lines after `pitch` in `turnHead()`, `behaviour.ts` |
| waves after so many visits of the cursor | `greetAt` in `stage.ts` |

Keep the limits in `compose()` (yaw −1…1, pitch −0.85…0.8). Beyond them there is no drawing.

## Rebuild the files from the drawings

Needed: Python 3.12 or newer, Node 20 or newer. The run takes about three minutes.

```bash
npm install && npm install --no-save playwright@1.63.0 && npx playwright install chromium
```

```bash
pip install -r pipeline/requirements.txt
```

```bash
python pipeline/build.py
```

The 19 drawings (1254 × 1254, white background, number 15 black) are not in this public repository. Put them into
`pipeline/drawings/`:

| File | Drawing | File | Drawing |
| --- | --- | --- | --- |
| `1.webp` | mouth W, OO | `11.webp` | thinking, hand at the chin |
| `2.webp` | mouth R, SH | `12.webp` | waving, head tilted |
| `3.webp` | mouth S, E | `13.webp` | waving, head upright (the resting head) |
| `4.webp` | mouth T | `14.webp` | looking down |
| `5.webp` | mouth L | `15.webp` | looking up |
| `6.webp` | mouth I, A | `16.webp` | looking right |
| `7.webp` | surprised | `17.webp` | looking left |
| `8.webp` | reading the phone | `18.webp` | mouth EE |
| `9.webp` | sipping chai | `19.webp` | mouth U |
| `10.webp` | holding chai | | |

The scripts contain landmarks read off exactly these drawings (`marks.py`, `e1_eyes.py`, `a1_arms.py`, `hinge.py`).
A changed drawing needs its landmarks checked.

## Known limits

- He turns about as far as the artist drew him. There is no profile and no back of the head.
- There is no drawing for the mouth shape F/V; he uses "E".
- The texture holds him about 900 pixels wide, so the canvas stops at 1000 pixels per side (`MAX_SIDE` in `stage.ts`).
  At his desktop size that covers screens with up to 2.2 pixels per point.
