"""
Rebuild the character's textures and rig from the drawings.

    python build.py                    everything
    python build.py --from x2_pack     only this step and the ones after it
    python build.py --out some/folder  write somewhere else than ../install/public/character/rig
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CHARACTER_BUILD", HERE))

STEPS = [
    # body and head cut out of their white background
    "s3_bodylayer", "s4_bodymatte", "h1_head",
    # which point of the resting face is where in the other head poses
    "m1_sift", "g1_glasses", "e2_lids", "m3_head", "m4_fit",
    # faces without glasses, glasses without a face
    "p1_plates", "p2_glass", "p3_arms", "g2_grid", "h3_beard", "p4_finish", "p6_rim", "p7_frame",
    # eyes
    "e3_eyeball", "e4_lidmove", "e5_closed",
    # mouths and expressions
    "m5_mouth", "p5_mouth", "m6_expr", "m7_look",
    # arms, cup, phone, and the shadow under the chin
    "a1_arms", "a2_sip", "a3_chai", "c1_chin",
    # one texture atlas and one rig file
    "x2_pack",
]  # fmt: skip


def run(name, *command):
    start = time.time()
    done = subprocess.run([str(c) for c in command], cwd=HERE, capture_output=True, text=True)
    print(f"{name:14} {time.time() - start:6.1f} s", flush=True)
    if done.returncode:
        sys.exit(f"{done.stdout}\n{done.stderr}\n{name} failed")


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--from", dest="first", choices=[*STEPS, "still"], default=STEPS[0])
    ask.add_argument("--out", type=Path, default=HERE.parent / "install/public/character/rig")
    options = ask.parse_args()
    out = options.out.resolve()

    missing = [n for n in range(1, 20) if not (ROOT / f"drawings/{n}.webp").exists()]
    if missing:
        sys.exit(f"Put the 19 drawings into {ROOT / 'drawings'} as 1.webp … 19.webp (missing: {missing}). README.md lists which is which.")
    (ROOT / "work").mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    steps = STEPS[STEPS.index(options.first) :] if options.first in STEPS else []
    if "h3_beard" in steps and "h1_head" not in steps:
        steps.insert(0, "h1_head")  # h3_beard refines two of its cut-outs in place, the steps before need fresh ones
    for step in steps:
        run(step, sys.executable, f"{step}.py", *([out] if step == "x2_pack" else []))

    # the resting picture is the renderer's own first frame, so that picture and animation match exactly
    picture = ROOT / "work/still.png"
    run("still", "node", "still.mjs", out, picture)
    run("shadow", sys.executable, "y1_still.py", picture, out)
    print("written to", out)


if __name__ == "__main__":
    main()
