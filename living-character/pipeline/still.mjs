// Draws the resting pose with the site's own renderer and saves it: node still.mjs <rig folder> <picture.png>
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url), here = dirname(fileURLToPath(import.meta.url));
const { buildSync } = require("esbuild"), { chromium } = require("playwright");
const [rigFolder, picture] = process.argv.slice(2).map((p) => resolve(p));
const SIZE = 900;

const { outputFiles } = buildSync({ entryPoints: [join(here, "still_page.ts")], bundle: true, write: false, format: "iife", target: "es2020" });
const data = (file) => `data:image/webp;base64,${readFileSync(join(rigFolder, file)).toString("base64")}`;
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
try {
  const page = await browser.newPage();
  page.on("pageerror", (error) => { throw error; });
  await page.setContent("<canvas></canvas>");
  await page.addScriptTag({ content: outputFiles[0].text });
  const rig = JSON.parse(readFileSync(join(rigFolder, "rig.json"), "utf8"));
  const png = await page.evaluate(([rig, files, size]) => window.still(rig, files, size), [rig, rig.files.map(([name]) => data(name)), SIZE]);
  writeFileSync(picture, Buffer.from(png.split(",")[1], "base64"));
} finally {
  await browser.close();
}
