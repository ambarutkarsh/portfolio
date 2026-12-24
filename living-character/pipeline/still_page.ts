import { CharacterRenderer, restFrame, VIEW } from "../install/src/components/hero/character/renderer";
import { parseRig } from "../install/src/components/hero/character/rig";

/** the resting pose as a PNG; size = picture side in pixels */
async function still(json: Parameters<typeof parseRig>[0], files: string[], size: number) {
  const rig = parseRig(json), k = size / 1254, x = Math.floor(VIEW.x0 * k), y = Math.floor(VIEW.y0 * k);
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(VIEW.x1 * k) - x;
  canvas.height = Math.ceil(VIEW.y1 * k) - y;
  const gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false, preserveDrawingBuffer: true })!;
  const renderer = new CharacterRenderer(gl, rig);
  renderer.cover({ x0: x / k, y0: y / k, x1: (x + canvas.width) / k, y1: (y + canvas.height) / k });
  for (let i = 0; i < files.length; i++) {
    const picture = await (await fetch(files[i])).blob();
    renderer.addTexture(i, await createImageBitmap(picture, { premultiplyAlpha: "premultiply", colorSpaceConversion: "none" }));
  }
  renderer.render(restFrame());
  const out = document.createElement("canvas");
  out.width = out.height = size;
  out.getContext("2d")!.drawImage(canvas, x, y);
  return out.toDataURL("image/png");
}

Object.assign(window, { still });
