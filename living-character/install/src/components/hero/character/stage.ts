/**
 * Puts the character on the page: files, canvas, clock and pointer.
 * How he behaves is decided in behaviour.ts, how he is drawn in renderer.ts.
 */
import { Character } from "./behaviour";
import { clamp } from "./motion";
import { CharacterRenderer, needsPremultiplyFlag, VIEW } from "./renderer";
import { parseRig, type Rig } from "./rig";

const FILES = "/character/rig/";
/** the part of the drawing (px) where his face can be grabbed */
const HEAD = { x0: 330, y0: 20, x1: 930, y1: 790 };
/** the point between his eyes, the origin of everything he looks at */
const EYES = { x: 625, y: 405 };
/** the atlas holds the drawing about 900 px wide, a bigger canvas would show nothing new */
const MAX_SIDE = 1000;
/** on fast displays, frames closer together than this are skipped while he just stands there */
const CALM_STEP = 0.0105;

export interface StageOptions {
  label: string;
  /** his first picture is on the canvas; it is exactly the resting picture */
  onReady(): void;
  /** no WebGL, lost context or missing files: keep showing the resting picture */
  onFail(): void;
  /** his face was pulled */
  onPulled(): void;
  /** as long as this returns true he stays in his resting pose */
  hold(): boolean;
}

let rigFile: Promise<Rig> | null = null;
const loadRig = () => (rigFile ??= get("rig.json").then((r) => r.json()).then(parseRig).catch((e) => { rigFile = null; throw e; }));

async function get(name: string) {
  const r = await fetch(FILES + name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r;
}

/** decoded off the main thread where possible, unless `plain` */
async function loadPicture(name: string, plain = false): Promise<ImageBitmap | HTMLImageElement> {
  const blob = await (await get(name)).blob();
  if (!plain && typeof createImageBitmap === "function") {
    try { return await createImageBitmap(blob, { premultiplyAlpha: "premultiply" }); } catch { /* old browser, use an <img> */ }
  }
  const image = new Image(), url = URL.createObjectURL(blob);
  image.src = url;
  try { await image.decode(); } finally { URL.revokeObjectURL(url); }
  return image;
}

export class Stage {
  /** null until his files are there */
  character: Character | null = null;
  private readonly canvas = document.createElement("canvas");
  private gl: WebGLRenderingContext | null = null;
  private renderer: CharacterRenderer | null = null;
  private readonly watcher: ResizeObserver;
  private readonly offs: (() => void)[] = [];
  private alive = true;
  private visible = false;
  private raf = 0;
  private last = -1;
  /** drawn in software: spend less on it */
  private frugal = false;
  /** the size and density the canvas was last made for */
  private fitted = "";
  private box = { left: 0, top: 0, width: 1 };
  private measured = false;
  private pointer = { x: 0, y: 0, known: false };
  private grab: { id: number; x: number; y: number; far: number } | null = null;
  private visits = 0;
  private greetAt = 4 + Math.round(Math.random());

  constructor(private readonly host: HTMLElement, private readonly options: StageOptions) {
    const { canvas } = this;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", options.label);
    canvas.dataset.testid = "hero-character";
    canvas.style.cssText = "position:absolute;visibility:hidden;pointer-events:none";
    host.append(canvas);

    this.watcher = new ResizeObserver(() => this.resize());
    this.listen(canvas, "webglcontextlost", (e: Event) => { e.preventDefault(); this.renderer = null; this.leave(); });
    this.listen(canvas, "webglcontextrestored", () => void this.build());
    this.listenToPeople();
    void this.build();
  }

  /** Runs only while he can be seen. His own clock stands still in between, so nothing jumps when he comes back. */
  setVisible(visible: boolean) {
    this.visible = visible;
    this.run();
  }

  dispose() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    this.watcher.disconnect();
    for (const off of this.offs) off();
    this.renderer?.dispose();
    this.canvas.remove();
  }

  // ---- picture ---------------------------------------------------------------------------

  private context() {
    const want: WebGLContextAttributes = { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false };
    const fast = this.canvas.getContext("webgl", { ...want, failIfMajorPerformanceCaveat: true });
    this.frugal = !fast;
    return fast ?? this.canvas.getContext("webgl", want);
  }

  private async build() {
    try {
      const gl = (this.gl ??= this.context());
      if (!gl) throw new Error("no WebGL");
      const probe = typeof createImageBitmap === "function" ? createImageBitmap(new ImageData(new Uint8ClampedArray([255, 255, 255, 64]), 1, 1), { premultiplyAlpha: "premultiply" }).catch(() => null) : null;
      const rig = await loadRig(), pictures = rig.files.map(([name]) => loadPicture(name));
      for (const p of pictures) p.catch(() => undefined);
      const [face, dot] = await Promise.all([pictures[0], probe]);
      if (!this.alive || gl.isContextLost()) return;
      const renderer = new CharacterRenderer(gl, rig, dot ? needsPremultiplyFlag(gl, dot) : true);
      const add = async (i: number, first: ImageBitmap | HTMLImageElement) => {
        for (const plain of [false, true]) {
          const picture = plain ? await loadPicture(rig.files[i][0], true) : first;
          if (!this.alive || gl.isContextLost()) return;
          renderer.addTexture(i, picture);
          if ("close" in picture) picture.close();
          const fine = renderer.proof(i);
          if (this.character) renderer.render(this.character.frame);          // nobody gets to see the test picture
          if (fine || gl.isContextLost()) return;
        }
        this.renderer = null;                                                 // better a still picture than a black shape
        throw new Error("the graphics driver does not show " + rig.files[i][0]);
      };
      await add(0, face);
      if (!this.alive || gl.isContextLost()) return;
      this.renderer = renderer;
      this.character ??= new Character(rig);
      this.watcher.observe(this.host);
      this.fitted = "";
      this.resize();
      this.canvas.style.visibility = "";
      this.options.onReady();
      this.run();
      // hands and mouths; he already looks around while these arrive
      for (let i = 1; i < pictures.length; i++) {
        const picture = await pictures[i];
        if (!this.alive || this.renderer !== renderer) return;
        await add(i, picture);
      }
    } catch {
      if (this.alive && !this.renderer) this.leave();
    }
  }

  private leave() {
    this.canvas.style.visibility = "hidden";
    this.options.onFail();
  }

  /**
   * Canvas pixels match screen pixels one to one, up to the resolution of the drawings. The canvas spans whole
   * multiples of 8 CSS px: such a box begins and ends on a whole screen pixel at every common pixel density, so the
   * browser never shifts or stretches it and he stands exactly where the still picture stood.
   */
  private resize() {
    const side = parseFloat(getComputedStyle(this.host).width), dpr = window.devicePixelRatio || 1;
    if (!side) return;
    this.measured = false;
    const { canvas, renderer } = this, scale = this.frugal ? Math.min(1, dpr) : Math.min(dpr, Math.max(1, MAX_SIDE / side)), fit = `${side} ${scale}`;
    if (fit === this.fitted) return;
    this.fitted = fit;
    const k = side / 1254, down = (v: number) => 8 * Math.floor((v * k) / 8), up = (v: number) => 8 * Math.ceil((v * k) / 8);
    const x0 = down(VIEW.x0), y0 = down(VIEW.y0), w = up(VIEW.x1) - x0, h = up(VIEW.y1) - y0;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    Object.assign(canvas.style, { left: `${x0}px`, top: `${y0}px`, width: `${w}px`, height: `${h}px` });
    renderer?.cover({ x0: x0 / k, y0: y0 / k, x1: (x0 + w) / k, y1: (y0 + h) / k });
    if (this.character) renderer?.render(this.character.frame);               // resizing wipes a canvas; fill it before the browser paints
  }

  // ---- clock -----------------------------------------------------------------------------

  private run() {
    if (!this.alive || !this.visible || document.hidden || !this.renderer) {
      cancelAnimationFrame(this.raf);
      this.raf = 0;
    } else if (!this.raf) {
      this.last = -1;
      this.raf = requestAnimationFrame(this.tick);
    }
  }

  private readonly tick = (now: number) => {
    const { character, renderer, last, canvas } = this;
    this.raf = 0;
    if (!renderer || !character) return;
    this.raf = requestAnimationFrame(this.tick);
    if (this.options.hold()) { this.last = -1; return; }
    const dt = last < 0 ? 1 / 60 : (now - last) / 1000;
    if (dt < (this.frugal ? 0.03 : character.calm ? CALM_STEP : 0.003)) return;
    this.last = now;
    this.sense(character);
    renderer.render(character.step(dt));
    const { mode, mouth } = character;
    if (canvas.dataset.mode !== mode) canvas.dataset.mode = mode;
    if (canvas.dataset.mouth !== mouth) canvas.dataset.mouth = mouth;
  };

  // ---- people ----------------------------------------------------------------------------

  private measure() {
    if (!this.measured) this.box = this.host.getBoundingClientRect();
    this.measured = true;
    return this.box;
  }

  private sense(character: Character) {
    const { x, y, known } = this.pointer;
    if (!known) return;
    const box = this.measure(), k = box.width / 1254, far = clamp(window.innerWidth * 0.42, 360, 760);
    character.lookAt((x - box.left - EYES.x * k) / far, (y - box.top - EYES.y * k) / far);
  }

  private overFace(e: PointerEvent) {
    const box = this.measure(), x = ((e.clientX - box.left) * 1254) / box.width, y = ((e.clientY - box.top) * 1254) / box.width;
    return x > HEAD.x0 && x < HEAD.x1 && y > HEAD.y0 && y < HEAD.y1 ? { x, y } : null;
  }

  private wave() {
    if (this.character && !this.character.busy) this.character.hello();
  }

  private listen<E extends Event>(target: EventTarget, type: string, f: (e: E) => void, passive = false) {
    target.addEventListener(type, f as EventListener, { passive });
    this.offs.push(() => target.removeEventListener(type, f as EventListener));
  }

  private listenToPeople() {
    const { host, pointer } = this;
    const notice = () => this.character?.notice();
    const cursor = (name: string) => { if (host.style.cursor !== name) host.style.cursor = name; };

    this.listen(window, "pointermove", (e: PointerEvent) => {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.known = e.pointerType !== "touch";                             // a finger is not a gaze target
      if (this.grab) {
        if (e.pointerId !== this.grab.id) return;
        const dx = e.clientX - this.grab.x, dy = e.clientY - this.grab.y, k = 1254 / this.measure().width;
        this.grab.far = Math.max(this.grab.far, Math.hypot(dx, dy));
        this.character?.pull(dx * k, dy * k);
      } else if (e.target instanceof Node && host.contains(e.target)) cursor(this.overFace(e) ? "grab" : "pointer");
      notice();
    }, true);
    this.listen(document.documentElement, "pointerleave", () => { pointer.known = false; this.character?.lookAway(); });

    this.listen(host, "pointerenter", () => {
      notice();
      if (++this.visits < this.greetAt) return;
      this.visits = 0;
      this.greetAt = 4 + Math.round(Math.random());
      this.wave();
    });
    this.listen(host, "pointerdown", (e: PointerEvent) => {
      if (!this.character || this.grab) return;
      this.measured = false;
      notice();
      const at = this.overFace(e);
      if (!at) return this.wave();
      this.character.hold(at.x, at.y);
      this.grab = { id: e.pointerId, x: e.clientX, y: e.clientY, far: 0 };
      cursor("grabbing");
      host.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    const release = (e: PointerEvent) => {
      if (!this.grab || e.pointerId !== this.grab.id) return;
      if (this.grab.far > 8) this.options.onPulled();
      this.grab = null;
      this.character?.release();
      cursor("grab");
    };
    this.listen(window, "pointerup", release);
    this.listen(window, "pointercancel", release);

    this.listen(window, "scroll", () => { this.measured = false; notice(); }, true);
    this.listen(window, "keydown", notice);
    this.listen(window, "resize", () => this.resize());                      // page zoom changes the pixel ratio without changing our size
    this.listen(document, "visibilitychange", () => this.run());
  }
}
