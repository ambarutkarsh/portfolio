// node demo/build.mjs           builds the page into demo/dist
// node demo/build.mjs --serve   builds it and shows it on http://localhost:4173
import { cpSync, createReadStream, existsSync, mkdirSync, rmSync, statSync } from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const { buildSync } = createRequire(import.meta.url)("esbuild");
const here = dirname(fileURLToPath(import.meta.url)), dist = join(here, "dist");
rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);
buildSync({ entryPoints: [join(here, "demo.ts")], outfile: join(dist, "demo.js"), bundle: true, format: "iife", target: "es2020", charset: "utf8" });
cpSync(join(here, "index.html"), join(dist, "index.html"));
cpSync(join(here, "../install/public/character/rig"), join(dist, "rig"), { recursive: true });
console.log("built", dist);

if (process.argv.includes("--serve")) {
  const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json", ".webp": "image/webp" };
  http.createServer((request, response) => {
    const path = normalize(decodeURIComponent(new URL(request.url, "http://x").pathname)), file = join(dist, path === "/" ? "index.html" : path);
    if (!file.startsWith(dist) || !existsSync(file) || !statSync(file).isFile()) return response.writeHead(404).end();
    response.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" });
    createReadStream(file).pipe(response);
  }).listen(4173, "localhost", () => console.log("http://localhost:4173"));
}
