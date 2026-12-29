/**
 * His name as lettering that loosens into grains near the pointer, gathers from dust when the opening leaves, and slips
 * away with the scroll. The real text stays in the page and is what shows whenever this cannot run.
 *
 * Two draws share one field, `loose`: where it is 0 the letters are drawn as a picture, and where it rises the picture
 * gives way to the grains that make the same letters. So there is no moment at which one is swapped for the other.
 */
const FIELD = `
uniform vec2 screen, lag; uniform vec3 pointer; uniform float unit, born, slip;
float reach(vec2 at) { float w = 84. * unit; vec2 d = at - pointer.xy, l = at - lag; return max(exp(-dot(d, d) / (w * w)), exp(-dot(l, l) / (w * w * 1.5)) * .45) * pointer.z; }`;
const GRAIN = `
precision highp float;
attribute vec4 home; attribute vec3 seed;
uniform float density, gap, time; uniform vec3 inkA, inkB, litA, litB;
varying vec4 ink; varying float soft;
${FIELD}
void main() {
  vec2 h = home.xy, p = h, d = h - pointer.xy, l = h - lag, drag = pointer.xy - lag;
  float w = 84. * unit, near = exp(-dot(d, d) / (w * w)) * pointer.z, wake = exp(-dot(l, l) / (w * w * 1.5)) * pointer.z * .45, loose = reach(h);
  p += d / (length(d) + .1 * w) * near * 27. * unit * (.6 + .8 * seed.x) + l / (length(l) + .4 * w) * wake * 13. * unit * (.4 + seed.y);
  p += drag * min(1., 80. * unit / (length(drag) + .001)) * loose * .2 * seed.z;
  p += vec2(sin(h.y * .022 / unit + time * .9 + seed.y * 2.4), cos(h.x * .02 / unit - time * .75 + seed.z * 2.4)) * loose * 7. * unit;
  float t = clamp(born - h.x / screen.x * .4 - seed.x * .3, 0., 1.), settled = 1. - pow(1. - t, 4.), a = home.z * smoothstep(0., .45, t);      // dust settles, left to right
  p += (seed.yz - .5) * vec2(170., 120.) * unit * (1. - settled);
  loose = max(loose, 1. - settled);
  float s = max(0., (slip - .05) * 1.85 - seed.x * .7);                                                                                     // and slips away with the scroll
  p += vec2(sin(seed.y * 6.283) * s * 60., s * s * 560.) * unit;
  a *= clamp(1. - s * 1.1, 0., 1.);
  loose = max(loose, smoothstep(0., .16, slip));
  float size = max(1.5, gap * mix(2.1, 1.12 + .55 * seed.y, smoothstep(.08, .6, loose)) * density);
  a *= smoothstep(0., .07, loose);
  soft = 1. / size;
  ink = vec4(mix(mix(inkA, inkB, home.w), mix(litA, litB, home.w), loose * (.25 + .6 * seed.z) * (1. - smoothstep(0., .1, slip))), a);
  gl_Position = vec4(p / screen * vec2(2., -2.) + vec2(-1., 1.), 0., 1.);
  gl_PointSize = size;
}`;
const GRAIN_INK = `
precision mediump float; varying vec4 ink; varying float soft;
void main() { float a = smoothstep(.5, .5 - soft * 1.2, length(gl_PointCoord - .5)) * ink.a; gl_FragColor = vec4(ink.rgb * a, a); }`;
const SHEET = `attribute vec2 corner; varying vec2 at; void main() { at = vec2(corner.x * .5 + .5, .5 - corner.y * .5); gl_Position = vec4(corner, 0., 1.); }`;
const SHEET_INK = `
precision highp float; varying vec2 at; uniform sampler2D letters;
${FIELD}
void main() {
  vec2 h = at * screen;
  float t = clamp(born - h.x / screen.x * .4 - .3, 0., 1.), loose = max(max(reach(h), pow(1. - t, 4.)), smoothstep(0., .16, slip));
  gl_FragColor = texture2D(letters, at) * (1. - smoothstep(.05, .26, loose));
}`;
const UNIFORMS = ["screen", "lag", "pointer", "unit", "born", "slip", "density", "gap", "time", "inkA", "inkB", "litA", "litB"] as const;
type Program = { program: WebGLProgram; at: Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null> };
type Colour = [number, number, number];

/** how long the dust takes to settle, in seconds */
const SETTLED = 1.8;
const ease = (dt: number, speed: number) => 1 - Math.exp(-dt * speed);
const colour = (css: string): Colour => { const [r = 0, g = 0, b = 0] = (css.match(/[\d.]+/g) ?? []).map(Number); return [r / 255, g / 255, b / 255]; };

export class Grains {
  private readonly canvas = document.createElement("canvas");
  private readonly gl: WebGLRenderingContext;
  private readonly grain: Program;
  private readonly sheet: Program;
  private readonly stores: WebGLBuffer[];
  private readonly offs: (() => void)[] = [];
  private readonly watcher: ResizeObserver;
  private readonly seer: IntersectionObserver;
  private alive = true; private seen = true; private raf = 0; private last = 0; private time = 0;
  private w = 1; private h = 1; private density = 1; private gap = 1; private unit = 1; private count = 0;
  private inks: [Colour, Colour, Colour, Colour] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
  private slip = 0; private born: number; private waiting: boolean;
  private pointer = { x: 0, y: 0, on: false }; private at = { x: 0, y: 0 }; private lag = { x: 0, y: 0 }; private presence = 0;

  /** `waits`: nothing shows until gather() is called. Throws where the graphics card cannot do this. */
  constructor(private readonly host: HTMLElement, private readonly words: HTMLElement[], waits: boolean) {
    const gl = this.canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, failIfMajorPerformanceCaveat: true });
    if (!gl) throw new Error("no WebGL");
    this.gl = gl;
    this.waiting = waits;
    this.born = waits ? 0 : SETTLED;
    this.grain = this.link(GRAIN, GRAIN_INK, ["home", "seed"]);
    this.sheet = this.link(SHEET, SHEET_INK, ["corner"]);
    this.stores = [0, 1, 2].map(() => gl.createBuffer()!);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stores[2]);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this.canvas.setAttribute("aria-hidden", "true");
    host.append(this.canvas);
    this.listen(this.canvas, "webglcontextlost", () => this.dispose());
    const move = (e: PointerEvent) => this.point(e);
    this.listen(window, "pointermove", move);
    this.listen(window, "pointerdown", move);
    // a finger leaves nothing behind when it lifts, so the grains stay open a moment longer
    let hold = 0;
    const lift = (e: PointerEvent) => { if (e.pointerType === "mouse") return; window.clearTimeout(hold); hold = window.setTimeout(() => { this.pointer.on = false; }, 700); };
    this.listen(window, "pointerup", lift);
    this.listen(window, "pointercancel", lift);
    this.offs.push(() => window.clearTimeout(hold));
    this.listen(document.documentElement, "pointerleave", () => { this.pointer.on = false; });
    this.seer = new IntersectionObserver(([e]) => { this.seen = e.isIntersecting; this.wake(); });
    this.seer.observe(host);
    this.watcher = new ResizeObserver(() => this.fit());
    this.watcher.observe(host);
    this.fit();
  }

  /** the dust starts to settle into the letters */
  gather() { if (!this.waiting) return; this.waiting = false; this.last = 0; this.wake(); }
  /** 0: the name stands. 1: it has slipped away */
  slide(to: number) { if (to !== this.slip) { this.slip = to; this.wake(); } }
  /** false once the graphics card has given up; the plain letters are back by then */
  get running() { return this.alive; }
  /** the theme changed */
  recolour() { this.fit(); }

  dispose() {
    if (!this.alive) return;
    this.alive = false;
    cancelAnimationFrame(this.raf);
    this.offs.forEach((off) => off());
    this.watcher.disconnect();
    this.seer.disconnect();
    this.canvas.remove();
    this.words.forEach((w) => { w.style.opacity = ""; });
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  private listen<E extends Event>(to: EventTarget, name: string, f: (e: E) => void) { to.addEventListener(name, f as EventListener, { passive: true }); this.offs.push(() => to.removeEventListener(name, f as EventListener)); }

  private link(vertex: string, fragment: string, slots: string[]): Program {
    const { gl } = this, program = gl.createProgram()!;
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) { const s = gl.createShader(type)!; gl.shaderSource(s, code); gl.compileShader(s); gl.attachShader(program, s); }
    slots.forEach((name, i) => gl.bindAttribLocation(program, i, name));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "link");
    return { program, at: Object.fromEntries(UNIFORMS.map((n) => [n, gl.getUniformLocation(program, n)])) as Program["at"] };
  }

  /** reads the letters off the page: where they stand, how large, in which colour */
  private fit() {
    const { gl, canvas, host, words } = this, box = host.getBoundingClientRect(), k = box.width / (host.offsetWidth || 1) || 1;
    if (!this.alive || !host.offsetWidth) return;
    this.w = host.offsetWidth; this.h = host.offsetHeight; this.density = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(this.w * this.density); canvas.height = Math.round(this.h * this.density);
    const face = document.createElement("canvas"), f = face.getContext("2d")!, tile = document.createElement("canvas"), g = tile.getContext("2d", { willReadFrequently: true })!, X = 2, homes: number[] = [], seeds: number[] = [];
    face.width = canvas.width; face.height = canvas.height; f.scale(this.density, this.density);
    const styles = words.map((w) => getComputedStyle(w)), inks = styles.map((s) => colour(s.color)), size = parseFloat(styles[0].fontSize);
    this.unit = Math.max(0.42, size / 205);
    const gap = (this.gap = Math.max(0.85, size / 137));
    // the first name lights up in a paler blue, the surname in the colour of the first
    this.inks = [inks[0], inks[1], inks[0].map((c) => c + (1 - c) * 0.28) as Colour, inks[0]];
    words.forEach((word, i) => {
      const px = parseFloat(styles[i].fontSize), r = word.getBoundingClientRect(), left = (r.left - box.left) / k, top = (r.top - box.top) / k, wide = r.width / k, tall = r.height / k, text = word.textContent ?? "", y0 = Math.floor(top);
      tile.width = Math.ceil((wide + px * 0.2) * X); tile.height = (Math.ceil(tall) + 2) * X;
      const x0 = left - px * 0.05;
      for (const c of [f, g]) { c.font = `900 ${px}px ${styles[i].fontFamily}`; c.letterSpacing = `${-0.045 * px}px`; c.fillStyle = styles[i].color; }
      const m = g.measureText("H"), base = top + (tall + m.fontBoundingBoxAscent - m.fontBoundingBoxDescent) / 2;
      f.fillText(text, left, base);
      g.setTransform(X, 0, 0, X, 0, 0);
      g.fillText(text, left - x0, base - y0);
      const ink = g.getImageData(0, 0, tile.width, tile.height).data;
      for (let y = 0, row = 0; y * X < tile.height - 1; y += gap * 0.866, row++) for (let x = ((row % 2) * gap) / 2; x * X < tile.width - 1; x += gap) {
        const a = ink[(((y * X) | 0) * tile.width + ((x * X) | 0)) * 4 + 3] / 255;
        if (a > 0.35) { homes.push(x0 + x, y0 + y, Math.min(1, a * 1.1), i); seeds.push(Math.random(), Math.random(), Math.random()); }
      }
    });
    this.count = seeds.length / 3;
    [homes, seeds].forEach((v, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, this.stores[i]); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW); });
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, face);
    gl.viewport(0, 0, canvas.width, canvas.height);
    this.draw();
    words.forEach((w) => { w.style.opacity = "0"; });
    this.wake();
  }

  private point(e: PointerEvent) {
    if (this.slip > 0.02 || !this.seen) return;
    const r = this.host.getBoundingClientRect(), p = this.pointer;
    p.x = e.clientX - r.left; p.y = e.clientY - r.top; p.on = true;
    if (this.presence < 0.01) { this.at.x = this.lag.x = p.x; this.at.y = this.lag.y = p.y; }
    this.wake();
  }

  /** how far the pointer is from the nearest letters */
  private away() { const { x, y } = this.at; return Math.min(...this.words.map((w) => Math.hypot(Math.max(w.offsetLeft - x, 0, x - w.offsetLeft - w.offsetWidth), Math.max(w.offsetTop - y, 0, y - w.offsetTop - w.offsetHeight)))); }

  private wake() { if (!this.raf && this.alive && this.seen && !this.waiting) this.raf = requestAnimationFrame((now) => this.frame(now)); }

  // everything eases by the time that has passed, so it moves the same at 60 and at 120 frames a second
  private frame(now: number) {
    this.raf = 0;
    const dt = Math.min(0.034, (now - (this.last || now)) / 1000), { pointer, at, lag } = this, on = pointer.on && this.slip < 0.02;
    this.last = now; this.time += dt; this.born = Math.min(SETTLED, this.born + dt);
    this.presence += ((on ? 1 : 0) - this.presence) * ease(dt, on ? 5 : 3.2);
    if (on) { at.x += (pointer.x - at.x) * ease(dt, 13); at.y += (pointer.y - at.y) * ease(dt, 13); }
    lag.x += (at.x - lag.x) * ease(dt, 4); lag.y += (at.y - lag.y) * ease(dt, 4);
    if (!on && this.presence < 0.002) this.presence = 0;
    this.draw();
    // sleeps when the next picture would be the same: nobody near the letters, or nobody at all
    const parked = on && this.away() > 250 * this.unit && Math.hypot(pointer.x - at.x, pointer.y - at.y) + Math.hypot(at.x - lag.x, at.y - lag.y) < 0.5;
    if (this.born < SETTLED || (on ? !parked : this.presence > 0)) this.wake(); else this.last = 0;
  }

  private draw() {
    const { gl } = this;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (this.slip >= 1 || this.waiting) return;
    for (const { program, at } of [this.sheet, this.grain]) {
      gl.useProgram(program);
      gl.uniform2f(at.screen, this.w, this.h); gl.uniform2f(at.lag, this.lag.x, this.lag.y); gl.uniform3f(at.pointer, this.at.x, this.at.y, this.presence);
      gl.uniform1f(at.unit, this.unit); gl.uniform1f(at.born, this.born); gl.uniform1f(at.slip, this.slip);
      gl.enableVertexAttribArray(0);
      if (program === this.sheet.program) {
        gl.disableVertexAttribArray(1);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.stores[2]); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      } else if (this.presence > 0 || this.slip > 0 || this.born < SETTLED) {
        gl.uniform1f(at.density, this.density); gl.uniform1f(at.gap, this.gap); gl.uniform1f(at.time, this.time);
        (["inkA", "inkB", "litA", "litB"] as const).forEach((n, i) => gl.uniform3fv(at[n], this.inks[i]));
        gl.enableVertexAttribArray(1);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.stores[0]); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.stores[1]); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, this.count);
      }
    }
  }
}
