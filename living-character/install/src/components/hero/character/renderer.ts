import { handWeight, type Affine, type ArmFrame, type ArmName } from "./arms";
import { LOOKS, MOUTHS, SIDES, type DrawnPose, type Mesh, type PoseKey, type Quad, type Rig, type Zone } from "./rig";
import { FADE_FRAG, FADE_VERT, LAYER_FRAG, LAYER_VERT, STEAM_FRAG, STEAM_VERT } from "./shaders";

/** Everything needed to draw one picture. Pure numbers in drawing px and radians, no time. */
export interface Frame {
  /** head turn, -1 (screen left) .. 1; the ends are the artist's own side drawings */
  yaw: number;
  /** -1 looking down .. 1 looking up */
  pitch: number;
  roll: number;
  headX: number;
  headY: number;
  /** iris offset */
  gazeX: number;
  gazeY: number;
  /** eyelids: 0 as drawn, 1 closed, slightly negative = opened wider */
  lidUp: number;
  lidLo: number;
  /** 0..1 chest expansion */
  breath: number;
  bodyX: number;
  bodyY: number;
  /** shoulder lift, screen left and right */
  shrugL: number;
  shrugR: number;
  /** share of every drawn mouth, the rest is the closed smile */
  mouth: Float32Array;
  /** share of the drawn looks: surprised, thoughtful, reading */
  looks: Float32Array;
  /** face being pulled: grab point and pull */
  tugX: number;
  tugY: number;
  tugDX: number;
  tugDY: number;
  arms: [ArmFrame, ArmFrame];
  /** seconds, only drives the steam */
  time: number;
}

const still: Affine = [1, 0, 0, 1, 0, 0];
const noArm = (): ArmFrame => ({ name: null, fore: still, hand: still, shadow: 0, rim: 0, steam: 0 });
export const restFrame = (): Frame => ({
  yaw: 0, pitch: 0, roll: 0, headX: 0, headY: 0, gazeX: 0, gazeY: 0, lidUp: 0, lidLo: 0, breath: 0, bodyX: 0, bodyY: 0, shrugL: 0, shrugR: 0,
  mouth: new Float32Array(MOUTHS.length), looks: new Float32Array(LOOKS.length), tugX: 0, tugY: 0, tugDX: 0, tugDY: 0, arms: [noArm(), noArm()], time: 0,
});

/** The part of drawing space the canvas shows. Wider than the drawing so hair and hands never touch an edge. */
export const VIEW = { x0: -110, y0: -110, x1: 1364, y1: 1254 };
/** the shirt dissolves towards the bottom of the picture */
const FADE_FROM = 1112;
const TUG_SPREAD = 165;
const PIVOT: [number, number] = [630, 800];
/** for each atlas file a point that must not be dark or empty: his shirt, and the palm of his waving hand */
const PROOF: [number, number][] = [[420, 930], [1060, 690]];

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

interface Geometry {
  base: Float32Array;
  pos: Float32Array;
  posBuf: WebGLBuffer;
  index: WebGLBuffer;
  count: number;
}
interface Skin {
  uv: WebGLBuffer;
  rect: Float32Array;
}
/** a surface with one skin per drawn pose */
interface Morph extends Geometry {
  skins: Partial<Record<DrawnPose, Skin>>;
  /** yaw, yaw^2, pitch, pitch^2 */
  basis: Float32Array[];
}
/** a picture glued onto some rows of the head mesh */
interface Patch extends Skin {
  index: WebGLBuffer;
  count: number;
  offset: number;
  /** pictures with openings (eyes) replace what is below them; this is the area they replace */
  mask?: Skin;
}
interface Arm extends Geometry {
  skin: Skin;
  hand: Float32Array;
}

export class CharacterRenderer {
  private readonly gl: WebGLRenderingContext;
  private readonly rig: Rig;
  private layer!: { program: WebGLProgram; a: Record<string, number>; u: Record<string, WebGLUniformLocation | null> };
  private fade!: { program: WebGLProgram; p: number; m: WebGLUniformLocation | null; buf: WebGLBuffer; count: number };
  private steam!: { program: WebGLProgram; p: number; u: Record<string, WebGLUniformLocation | null>; buf: WebGLBuffer };
  private texture!: WebGLTexture;
  private loaded = new Set<number>();
  private head!: Morph;
  private glass!: Morph;
  private temples!: { l: Morph; r: Morph };
  private body!: Geometry & { skin: Skin; weights: Float32Array };
  private lids!: { pos: Float32Array; posBuf: WebGLBuffer; first: number; skins: Patch[]; look: Float32Array[]; travel: Float32Array };
  private mouths!: Patch[];
  private looks!: (Patch | null)[];
  private arms = {} as Record<ArmName, Arm>;
  private rim!: Geometry & { skin: Skin; a: Float32Array; b: Float32Array };
  private quad!: Geometry;
  private quadSkins: Record<string, Skin> = {};
  /** the part of the drawing that the canvas covers: VIEW and a few pixels more */
  private area = VIEW;
  private readonly view = new Float32Array(9);
  private readonly headM = new Float32Array(9);
  private chin = 0;

  /** @param premultiply see needsPremultiplyFlag */
  constructor(gl: WebGLRenderingContext, rig: Rig, private readonly premultiply = false) {
    this.gl = gl;
    this.rig = rig;
    this.setup();
  }

  // ---- setup ---------------------------------------------------------------------------

  private setup() {
    const { gl, rig } = this;
    const names = (p: WebGLProgram, list: string[]) => Object.fromEntries(list.map((n) => [n, gl.getUniformLocation(p, n)]));
    const program = link(gl, LAYER_VERT, LAYER_FRAG);
    this.layer = { program, a: Object.fromEntries(["p", "a", "b", "c"].map((n) => [n, gl.getAttribLocation(program, n)])), u: names(program, ["m", "t", "w", "ra", "rb", "rc", "k", "e", "g"]) };

    const strip: number[] = [], rows = 12;
    for (let i = 0; i <= rows + 1; i++) {                                     // the last row clears what the canvas shows below the drawing
      const y = i > rows ? VIEW.y1 + 99 : FADE_FROM + ((VIEW.y1 - FADE_FROM) * i) / rows, v = 1 - smooth(0, 1, i / rows);
      strip.push(VIEW.x0 - 99, y, v, VIEW.x1 + 99, y, v);
    }
    const fade = link(gl, FADE_VERT, FADE_FRAG);
    this.fade = { program: fade, p: gl.getAttribLocation(fade, "p"), m: gl.getUniformLocation(fade, "m"), buf: this.buffer(new Float32Array(strip)), count: strip.length / 3 };
    const steam = link(gl, STEAM_VERT, STEAM_FRAG);
    this.steam = { program: steam, p: gl.getAttribLocation(steam, "p"), u: names(steam, ["m", "b", "t", "k"]), buf: this.buffer(new Float32Array([-0.5, 0, 0, 0.5, 0, 0, -0.5, 1, 0, 0.5, 1, 0])) };

    this.texture = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, rig.atlas, rig.atlas, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.place(this.view, still);
    this.head = this.morphMesh(rig.head, "h", rig.head.outline);
    this.glass = this.morphMesh(rig.glass, "g");
    this.temples = { l: this.temple("l"), r: this.temple("r") };
    this.setupBody();
    this.setupLids();
    this.mouths = MOUTHS.map((n) => this.patch(rig.mouths[n], "m_" + n));
    this.looks = LOOKS.map((n) => (rig.sprites["b_" + n] ? this.patch(rig.looks[n], "b_" + n) : null));
    for (const n of ["wave", "chai", "phone", "think"] as ArmName[]) this.setupArm(n);
    const { n, uv, a, b } = rig.chai.rim, flat = (q: Quad) => Float32Array.from(q.flat());
    this.rim = { ...this.geometry(flat(a), n, a.length / n), skin: this.skin(flat(uv), "rim"), a: flat(a), b: flat(b) };
    this.quad = this.geometry(new Float32Array(8), 2, 2);
    const col = nearest(rig.head.x, 625), row = nearest(rig.head.y, 766);
    this.chin = (row * rig.head.x.length + col) * 2;
  }

  /** Tell him which part of the drawing the canvas covers exactly. Without this he would sit up to half a pixel off. */
  cover(area: typeof VIEW) {
    this.area = area;
    this.place(this.view, still);
  }

  /** drawing px, moved by an affine, to clip space */
  private place(out: Float32Array, [a, b, c, d, e, f]: Affine) {
    const { x0, y0, x1, y1 } = this.area, kx = 2 / (x1 - x0), ky = -2 / (y1 - y0), ox = -1 + (0.5 - x0) * kx, oy = 1 + (0.5 - y0) * ky;
    out[0] = a * kx; out[1] = b * ky; out[2] = 0;
    out[3] = c * kx; out[4] = d * ky; out[5] = 0;
    out[6] = e * kx + ox; out[7] = f * ky + oy; out[8] = 1;
  }

  /** Upload one of the atlas files. The face alone is enough to start drawing. */
  addTexture(file: number, image: TexImageSource) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    const bitmap = typeof ImageBitmap !== "undefined" && image instanceof ImageBitmap;
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, !bitmap || this.premultiply);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, this.rig.files[file][1], gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    this.loaded.add(file);
  }

  /**
   * Graphics drivers sometimes fail without an error and draw black or nothing. So draw him once and look at a point
   * that must show this file. Browsers that hide what is read back get the benefit of the doubt.
   */
  proof(file: number) {
    const { gl, area } = this, frame = restFrame(), px = new Uint8Array(4).fill(255), [x, y] = PROOF[file];
    if (file) frame.arms[0].name = "wave";
    this.render(frame);
    gl.readPixels(Math.floor(((x - area.x0) / (area.x1 - area.x0)) * gl.drawingBufferWidth), Math.floor(((area.y1 - y) / (area.y1 - area.y0)) * gl.drawingBufferHeight), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const fine = Math.max(px[0], px[1], px[2]) > 90;
    if (!fine) this.loaded.delete(file);
    return fine;
  }

  private buffer(data: Float32Array | Uint16Array, usage: number = this.gl.STATIC_DRAW) {
    const gl = this.gl, target = data instanceof Uint16Array ? gl.ELEMENT_ARRAY_BUFFER : gl.ARRAY_BUFFER, b = gl.createBuffer()!;
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, usage);
    return b;
  }

  private grid(nx: number, ny: number, keep?: (cell: number) => boolean) {
    const idx: number[] = [];
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i;
        if (!keep || keep(a)) idx.push(a, a + 1, a + nx, a + 1, a + nx + 1, a + nx);
      }
    return { index: this.buffer(new Uint16Array(idx)), count: idx.length };
  }

  private geometry(base: Float32Array, nx: number, ny: number): Geometry {
    return { base, pos: new Float32Array(base), posBuf: this.buffer(base, this.gl.DYNAMIC_DRAW), ...this.grid(nx, ny) };
  }

  private rect(name: string, inset = 0) {
    const { x, y, w, h } = this.rig.sprites[name], k = 1 / this.rig.atlas;
    return new Float32Array([(x + inset) * k, (y + inset) * k, (x + w - inset) * k, (y + h - inset) * k]);
  }

  /** where the points of a drawing sit in the atlas */
  private skin(points: Float32Array, name: string, outline?: Float32Array): Skin {
    const { x, y, w, h, box: [x0, y0, x1, y1] } = this.rig.sprites[name], k = 1 / this.rig.atlas, n = points.length / 2, uv = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      uv[i * 3] = (x + ((points[i * 2] + 0.5 - x0) / (x1 - x0)) * w) * k;
      uv[i * 3 + 1] = (y + ((points[i * 2 + 1] + 0.5 - y0) / (y1 - y0)) * h) * k;
      uv[i * 3 + 2] = outline ? outline[i] : 0;
    }
    return { uv: this.buffer(uv), rect: this.rect(name) };
  }

  private morphMesh(mesh: Mesh, prefix: string, outline?: Record<DrawnPose, Float32Array>): Morph {
    const nx = mesh.x.length, ny = mesh.y.length, base = new Float32Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) base.set([mesh.x[i], mesh.y[j]], (j * nx + i) * 2);
    const skins: Morph["skins"] = { C: this.skin(base, prefix + "C", outline?.C) };
    for (const k of SIDES) skins[k] = this.skin(base.map((v, i) => v + mesh.d[k][i]), prefix + k, outline?.[k]);
    return { ...this.geometry(base, nx, ny), skins, basis: basisOf(mesh.d) };
  }

  private temple(side: "l" | "r"): Morph {
    const nx = 7, ny = 3, quads = this.rig.temples[side];
    const fill = (q: Quad) => {
      const o = new Float32Array(nx * ny * 2);
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++)
          for (const c of [0, 1]) {
            const s = i / (nx - 1), t = j / (ny - 1);
            o[(j * nx + i) * 2 + c] = (q[0][c] * (1 - s) + q[1][c] * s) * (1 - t) + (q[3][c] * (1 - s) + q[2][c] * s) * t;
          }
      return o;
    };
    const base = fill(quads.C), skins: Morph["skins"] = {}, d = {} as Record<PoseKey, Float32Array>;
    for (const k of ["C", ...SIDES] as DrawnPose[]) {
      const p = fill(quads[k]);
      if (this.rig.sprites[side + k]) skins[k] = this.skin(p, side + k);
      if (k !== "C") d[k] = p.map((v, i) => v - base[i]);
    }
    return { ...this.geometry(base, nx, ny), skins, basis: basisOf(d) };
  }

  private setupBody() {
    const nx = 25, ny = 19, [, y0, , y1] = this.rig.sprites.body.box, base = new Float32Array(nx * ny * 2), w = new Float32Array(nx * ny * 5);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i, x = (i / (nx - 1)) * this.rig.size, y = y0 + (j / (ny - 1)) * (y1 - y0), down = 1 - smooth(980, 1240, y);
        base.set([x, y], k * 2);
        w[k * 5] = smooth(250, 60, Math.abs(x - 630)) * (1 - smooth(640, 880, y));     // neck and a little collar follow the head
        w[k * 5 + 1] = 1 - 0.75 * smooth(760, 1254, y);                                // rises with the breath
        w[k * 5 + 2] = ((x - 630) / 627) * smooth(680, 940, y);                        // widens with the breath
        w[k * 5 + 3] = smooth(520, 190, x) * down;                                     // shoulders
        w[k * 5 + 4] = smooth(740, 1070, x) * down;
      }
    this.body = { ...this.geometry(base, nx, ny), skin: this.skin(base, "body"), weights: w };
  }

  /** Cells of the head mesh that a picture touches; `at` gives each vertex' place in that picture. */
  private patch(zone: Zone, name: string): Patch {
    const { head, sprites } = this.rig, nx = head.x.length, [i0, j0, i1, j1] = zone.z, rows = j1 - j0, box = sprites[name].box, at = new Float32Array(nx * rows * 2);
    for (let j = 0; j < rows; j++)
      for (let i = 0; i < nx; i++) {
        const k = (j * nx + i) * 2, z = i >= i0 && i < i1 ? (j * (i1 - i0) + i - i0) * 2 : -1;
        at[k] = head.x[i] + (z < 0 ? 0 : zone.d[z]);
        at[k + 1] = head.y[j0 + j] + (z < 0 ? 0 : zone.d[z + 1]);
      }
    const hit = (a: number) => {
      const c = [a, a + 1, a + nx, a + nx + 1].map((v) => [at[v * 2], at[v * 2 + 1]]);
      return a % nx >= i0 && a % nx < i1 - 1 && c.some(([x]) => x > box[0]) && c.some(([x]) => x < box[2]) && c.some(([, y]) => y > box[1]) && c.some(([, y]) => y < box[3]);
    };
    const area = name.replace("b_", "q_");
    return { ...this.skin(at, name), ...this.grid(nx, rows, hit), offset: j0 * nx, mask: area !== name ? this.skin(at, area) : undefined };
  }

  private setupLids() {
    const { head, lids, sprites, looks } = this.rig, nx = head.x.length, y0 = Math.min(sprites.cl0.box[1], sprites.cl1.box[1]), y1 = Math.max(sprites.cl0.box[3], sprites.cl1.box[3]);
    const j0 = Math.max(0, head.y.findIndex((y) => y > y0) - 1), j1 = Math.min(head.y.length, head.y.findIndex((y) => y > y1) + 1);
    const flat: Zone = { z: [0, j0, nx, j1], d: new Float32Array(nx * (j1 - j0) * 2) };
    const pos = new Float32Array(nx * (j1 - j0) * 2);
    // how far each expression already moves the lid vertices
    const look = LOOKS.map((n) => {
      const { z: [a, b, c, d], d: f } = looks[n];
      return Float32Array.from(lids.idx, (v) => { const i = v % nx, j = Math.floor(v / nx); return i >= a && i < c && j >= b && j < d ? f[((j - b) * (c - a) + i - a) * 2 + 1] : 0; });
    });
    this.lids = { pos, posBuf: this.buffer(pos, this.gl.DYNAMIC_DRAW), first: j0 * nx * 2, skins: [this.patch(flat, "cl0"), this.patch(flat, "cl1")], look, travel: new Float32Array(nx) };
  }

  private setupArm(name: ArmName) {
    const nx = 10, ny = 17, [x0, y0, x1, y1] = this.rig.sprites["a_" + name].box, base = new Float32Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) base.set([x0 - 0.5 + ((x1 - x0) * i) / (nx - 1), y0 - 0.5 + ((y1 - y0) * j) / (ny - 1)], (j * nx + i) * 2);
    const hand = new Float32Array(nx * ny).map((_, i) => handWeight(name, base[i * 2], base[i * 2 + 1]));
    this.arms[name] = { ...this.geometry(base, nx, ny), skin: this.skin(base, "a_" + name), hand };
  }

  // ---- per frame -----------------------------------------------------------------------

  private upload(buf: WebGLBuffer, data: Float32Array) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  }

  /** Draw a surface with up to three skins. `bias` adds a constant, used by the multiply maps. */
  private draw(posBuf: WebGLBuffer, offset: number, index: WebGLBuffer, count: number, m: Float32Array, a: Skin, b: Skin, c: Skin, wa: number, wb: number, wc: number, alpha = 1, crisp = 0, bias = 0) {
    const gl = this.gl, { a: at, u } = this.layer;
    gl.uniformMatrix3fv(u.m, false, m);
    gl.uniform3f(u.w, wa, wb, wc);
    gl.uniform1f(u.k, alpha);
    gl.uniform1f(u.e, crisp);
    gl.uniform1f(u.g, bias);
    gl.uniform4fv(u.ra, a.rect);
    gl.uniform4fv(u.rb, b.rect);
    gl.uniform4fv(u.rc, c.rect);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.vertexAttribPointer(at.p, 2, gl.FLOAT, false, 0, offset * 8);
    gl.bindBuffer(gl.ARRAY_BUFFER, a.uv);
    gl.vertexAttribPointer(at.a, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, b.uv);
    gl.vertexAttribPointer(at.b, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, c.uv);
    gl.vertexAttribPointer(at.c, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
  }

  private drawPatch(p: Patch, posBuf: WebGLBuffer, offset: number, m: Float32Array, alpha: number) {
    if (alpha > 0.004) this.draw(posBuf, offset, p.index, p.count, m, p, p, p, 1, 0, 0, Math.min(1, alpha));
  }

  /** Blend the drawn poses into this surface. */
  private pose({ base, pos, basis: [a, b, c, d] }: Morph, yaw: number, pitch: number) {
    const y2 = yaw * yaw, p2 = pitch * pitch;
    for (let i = 0; i < pos.length; i++) pos[i] = base[i] + yaw * a[i] + y2 * b[i] + pitch * c[i] + p2 * d[i];
  }

  private displace(pos: Float32Array, zone: Zone, w: number) {
    const [i0, j0, i1, j1] = zone.z, nx = this.rig.head.x.length, d = zone.d;
    for (let j = j0, k = 0; j < j1; j++) for (let i = (j * nx + i0) * 2, e = (j * nx + i1) * 2; i < e; i++, k++) pos[i] += w * d[k];
  }

  /** Slide the eyelids. Every drawn pose has its own closing distance; they blend like the poses do. */
  private closeLids(f: Frame) {
    const { idx, up, lo } = this.rig.lids, pos = this.head.pos, { yaw, pitch } = f, look = this.lids.look;
    const at = (t: Record<DrawnPose, Float32Array>, i: number) => {
      const c = t.C[i], r = t.R[i] - c, l = t.L[i] - c, u = t.U[i] - c, d = t.D[i] - c;
      return c + ((r - l) / 2) * yaw + ((r + l) / 2) * yaw * yaw + ((u - d) / 2) * pitch + ((u + d) / 2) * pitch * pitch;
    };
    const shut = Math.max(0, f.lidUp), travel = this.lids.travel.fill(0), nx = travel.length;
    for (let i = 0; i < idx.length; i++) travel[idx[i] % nx] = Math.max(travel[idx[i] % nx], at(up, i));
    for (let i = 0; i < idx.length; i++) pos[idx[i] * 2 + 1] += f.lidUp * at(up, i) + f.lidLo * at(lo, i) - shut * (f.looks[0] * look[0][i] + f.looks[1] * look[1][i] + f.looks[2] * look[2][i]);
    // the drawn closed lid rides on the edge of the moving one
    const { pos: lid, first } = this.lids, y = this.rig.head.y;
    for (let i = 0; i < lid.length; i += 2) lid[i + 1] -= (1 - shut) * travel[(i / 2) % nx] * smooth(386, 404, y[Math.floor((first + i) / 2 / nx)]);
  }

  /** The face as an elastic skin: it follows the pull near the grab point and less further away. */
  private stretch(pos: Float32Array, f: Frame) {
    const { tugX: x, tugY: y, tugDX: dx, tugDY: dy } = f;
    if (Math.abs(dx) + Math.abs(dy) < 0.05) return;
    const k = 1 / (2 * TUG_SPREAD * TUG_SPREAD);
    for (let i = 0; i < pos.length; i += 2) {
      const u = pos[i] - x, v = pos[i + 1] - y, g = Math.exp(-(u * u + v * v) * k);
      pos[i] += dx * g;
      pos[i + 1] += dy * g;
    }
  }

  private skinOf(name: string, inset = 0) {
    return (this.quadSkins[name] ??= (() => {
      const [a, b, c, d] = this.rect(name, inset);
      return { uv: this.buffer(new Float32Array([a, b, 0, c, b, 0, a, d, 0, c, d, 0])), rect: this.rect(name) };
    })());
  }

  private drawQuad(name: string, m: Float32Array, x0: number, y0: number, x1: number, y1: number, tug?: Frame, alpha = 1, bias = 0) {
    const q = this.quad, p = q.pos, s = this.skinOf(name, bias || alpha < 0 ? 0.5 : 0);
    p[0] = x0; p[1] = y0; p[2] = x1; p[3] = y0; p[4] = x0; p[5] = y1; p[6] = x1; p[7] = y1;
    if (tug) this.stretch(p, tug);
    this.upload(q.posBuf, p);
    this.draw(q.posBuf, 0, q.index, q.count, m, s, s, s, 1, 0, 0, Math.abs(alpha), 0, bias);
  }

  render(f: Frame) {
    const gl = this.gl;
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.loaded.has(0)) return;
    gl.useProgram(this.layer.program);
    for (const n in this.layer.a) gl.enableVertexAttribArray(this.layer.a[n]);
    gl.enable(gl.BLEND);
    this.over();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(this.layer.u.t, 0);

    const arms = this.loaded.has(1) ? f.arms : [];
    this.moveHead(f);
    this.drawBody(f);
    this.shade();
    const jaw = this.head.pos, c = this.chin, jx = jaw[c] - this.head.base[c], jy = jaw[c + 1] - this.head.base[c + 1], box = this.rig.sprites.chin.box;
    this.drawQuad("chin", this.headM, box[0] - 0.5 + jx, box[1] - 0.5 + jy, box[2] - 0.5 + jx, box[3] - 0.5 + jy, undefined, -1);
    for (const a of arms) if (a.name && a.shadow > 0.01) this.drawShadow(a.name, a);
    this.over();
    this.drawHead(f);
    for (const a of arms) if (a.name) this.drawArm(a.name, a, f);
    this.drawFade();
  }

  private over() { this.gl.blendFunc(this.gl.ONE, this.gl.ONE_MINUS_SRC_ALPHA); }
  /** multiply colours, leave the opacity alone: shadows only fall on the character, never on the page behind */
  private shade() { this.gl.blendFuncSeparate(this.gl.DST_COLOR, this.gl.ZERO, this.gl.ZERO, this.gl.ONE); }

  private moveHead(f: Frame) {
    const { mouths, looks } = this.rig, { head, glass, lids } = this;
    this.pose(head, f.yaw, f.pitch);
    this.pose(glass, f.yaw, f.pitch);
    MOUTHS.forEach((n, i) => { if (f.mouth[i] > 0.002) this.displace(head.pos, mouths[n], f.mouth[i]); });
    lids.pos.set(head.pos.subarray(lids.first, lids.first + lids.pos.length));
    LOOKS.forEach((n, i) => { if (f.looks[i] > 0.002) this.displace(head.pos, looks[n], f.looks[i]); });
    this.closeLids(f);
    this.place(this.headM, turn(f.roll, PIVOT[0], PIVOT[1], f.headX + f.bodyX * 0.8, f.headY + f.bodyY));
  }

  private drawBody(f: Frame) {
    const { base, pos, weights: w, skin, posBuf, index, count } = this.body, c = Math.cos(f.roll) - 1, s = Math.sin(f.roll);
    for (let i = 0, k = 0; i < pos.length; i += 2, k += 5) {
      const x = base[i], y = base[i + 1], u = x - PIVOT[0], v = y - PIVOT[1];
      pos[i] = x + f.bodyX + w[k] * 0.6 * (u * c - v * s + f.headX + 9 * f.yaw) + w[k + 2] * f.breath * 5;
      pos[i + 1] = y + f.bodyY + w[k] * 0.6 * (u * s + v * c + f.headY) - w[k + 1] * f.breath * 5 - w[k + 3] * f.shrugL - w[k + 4] * f.shrugR;
    }
    this.upload(posBuf, pos);
    this.draw(posBuf, 0, index, count, this.view, skin, skin, skin, 1, 0, 0);
  }

  private drawHead(f: Frame) {
    const { head, glass, lids, headM: m } = this;
    // which drawings supply the pixels
    const wy = smooth(0.12, 0.88, Math.abs(f.yaw)), wp = smooth(0.12, 0.88, Math.abs(f.pitch)), rest = (1 - wy) * (1 - wp), sum = wy + wp || 1;
    const ws = ((1 - rest) * wy) / sum, wt = ((1 - rest) * wp) / sum, side = f.yaw >= 0 ? "R" : "L", tilt = f.pitch >= 0 ? "U" : "D";
    const surface = (s: Morph, alpha = 1, crisp = 0) => {
      const has = s.skins[side] ? 1 : 0;                                        // a hidden far temple has no picture of its own
      this.upload(s.posBuf, s.pos);
      this.draw(s.posBuf, 0, s.index, s.count, m, s.skins.C!, s.skins[side] ?? s.skins.C!, s.skins[tilt] ?? s.skins.C!, rest + (1 - has) * ws, has * ws, wt, alpha, crisp);
    };

    if (f.yaw > 0.6) this.drawFarTemple(f);
    for (const p of [head.pos, glass.pos, lids.pos]) this.stretch(p, f);
    this.drawEyes(f);
    surface(head, 1, this.gl.drawingBufferWidth / (this.area.x1 - this.area.x0) / 2);

    if (this.loaded.has(1)) this.drawLooks(f);
    if (f.lidUp > 0.3) {
      this.upload(lids.posBuf, lids.pos);
      for (const p of lids.skins) this.drawPatch(p, lids.posBuf, 0, m, smooth(0.3, 0.8, f.lidUp));
    }
    if (this.loaded.has(1)) {
      let later = 0;                                                            // stacked so that the final mix has exactly the wanted shares
      for (let i = 0; i < MOUTHS.length; i++) later += f.mouth[i];
      for (let i = 0; i < MOUTHS.length; i++) {
        later -= f.mouth[i];
        if (f.mouth[i] > 0.004) this.drawPatch(this.mouths[i], head.posBuf, this.mouths[i].offset, m, f.mouth[i] / Math.max(0.001, 1 - later));
      }
    }

    for (const [t, away] of [[this.temples.l, -f.yaw], [this.temples.r, f.yaw]] as const) {
      const seen = 1 - smooth(0.3, 0.6, away);                                  // the far temple swings behind its hinge
      if (seen <= 0) continue;
      this.pose(t, f.yaw, f.pitch);
      this.stretch(t.pos, f);
      surface(t, seen);
    }
    surface(glass);
  }

  /** Turned right, the far temple shows through the lens in the gap between cheek and frame. It lives behind the head. */
  private drawFarTemple(f: Frame) {
    const { x, y, d } = this.rig.glass, { pos, base } = this.glass, k = (x.length * (Math.floor(y.length / 4) + 1) - 1) * 2;
    const dx = pos[k] - base[k] - d.R[k], dy = pos[k + 1] - base[k + 1] - d.R[k + 1], [x0, y0, x1, y1] = this.rig.sprites.tR.box;
    this.drawQuad("tR", this.headM, x0 - 0.5 + dx, y0 - 0.5 + dy, x1 - 0.5 + dx, y1 - 0.5 + dy, f);
  }

  /** Brows and eyelids as drawn for a look. They swap out the base face, then the eyeballs go back in behind the new openings. */
  private drawLooks(f: Frame) {
    const gl = this.gl;
    let any = false;
    this.looks.forEach((p, i) => {
      const w = f.looks[i];
      if (!p?.mask || w < 0.004) return;
      any = true;
      gl.blendFunc(gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
      this.draw(this.head.posBuf, p.offset, p.index, p.count, this.headM, p.mask, p.mask, p.mask, 1, 0, 0, w);
      gl.blendFunc(gl.ONE, gl.ONE);
      this.draw(this.head.posBuf, p.offset, p.index, p.count, this.headM, p, p, p, 1, 0, 0, w);
    });
    if (!any) return;
    gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    this.drawEyes(f, true);
    this.over();
  }

  /** `under`: behind what is already there, so front to back */
  private drawEyes(f: Frame, under = false) {
    const q = (a: number, b: number, t: number) => ((a - b) / 2) * t + ((a + b) / 2) * t * t;
    this.rig.eyes.forEach((e, i) => {
      const cx = e.mid[0] + q(e.d.R[0], e.d.L[0], f.yaw) + q(e.d.U[0], e.d.D[0], f.pitch), cy = e.mid[1] + q(e.d.R[1], e.d.L[1], f.yaw) + q(e.d.U[1], e.d.D[1], f.pitch);
      const sx = 1 + q(e.w.R - 1, e.w.L - 1, f.yaw), ix = cx + (e.iris[0] - e.mid[0]) * sx + f.gazeX, iy = cy + (e.iris[1] - e.mid[1]) + f.gazeY;
      const put = (name: string, x: number, y: number) => {
        const b = this.rig.sprites[name].box;
        this.drawQuad(name, this.headM, x + b[0] * sx, y + b[1], x + b[2] * sx, y + b[3], f);
      };
      if (!under) put("sc" + i, cx, cy);
      put("ir" + i, ix, iy);
      if (under) put("sc" + i, cx, cy);
    });
  }

  private readonly armM = new Float32Array(9);

  private drawShadow(name: ArmName, a: ArmFrame) {
    const [x0, y0, x1, y1] = this.rig.sprites["s_" + name].box;
    this.place(this.armM, a.fore);
    this.drawQuad("s_" + name, this.armM, x0 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5, undefined, a.shadow, 1 - a.shadow || 1e-6);
  }

  private drawArm(name: ArmName, a: ArmFrame, f: Frame) {
    const arm = this.arms[name], { base, pos, hand } = arm, F = a.fore, H = a.hand;
    const bend = (src: Float32Array, dst: Float32Array, weight: (i: number) => number) => {
      for (let i = 0; i < src.length; i += 2) {
        const x = src[i], y = src[i + 1], h = weight(i / 2), n = 1 - h;
        dst[i] = n * (F[0] * x + F[2] * y + F[4]) + h * (H[0] * x + H[2] * y + H[4]);
        dst[i + 1] = n * (F[1] * x + F[3] * y + F[5]) + h * (H[1] * x + H[3] * y + H[5]);
      }
    };
    bend(base, pos, (i) => hand[i]);
    this.upload(arm.posBuf, pos);
    this.draw(arm.posBuf, 0, arm.index, arm.count, this.view, arm.skin, arm.skin, arm.skin, 1, 0, 0);
    if (name !== "chai") return;
    if (a.rim > 0.004) {
      // the cup's opening: seen from above while holding, almost edge-on at the lips
      const r = this.rim, mid = r.base;
      for (let i = 0; i < mid.length; i++) mid[i] = r.b[i] + (r.a[i] - r.b[i]) * a.rim;
      bend(mid, r.pos, () => 1);
      this.upload(r.posBuf, r.pos);
      this.draw(r.posBuf, 0, r.index, r.count, this.view, r.skin, r.skin, r.skin, 1, 0, 0, smooth(0, 0.45, a.rim));
    }
    if (a.steam > 0.01) {
      const x = 515, y = 606, gl = this.gl, s = this.steam;
      gl.useProgram(s.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, s.buf);
      gl.enableVertexAttribArray(s.p);
      gl.vertexAttribPointer(s.p, 3, gl.FLOAT, false, 0, 0);
      gl.uniformMatrix3fv(s.u.m, false, this.view);
      gl.uniform4f(s.u.b, H[0] * x + H[2] * y + H[4], H[1] * x + H[3] * y + H[5], 190, -215);
      gl.uniform1f(s.u.t, f.time);
      gl.uniform1f(s.u.k, a.steam);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.useProgram(this.layer.program);
    }
  }

  private drawFade() {
    const { program, p, m, buf, count } = this.fade, gl = this.gl;
    gl.useProgram(program);
    gl.blendFunc(gl.ZERO, gl.SRC_ALPHA);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(p);
    gl.vertexAttribPointer(p, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix3fv(m, false, this.view);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, count);
  }

  dispose() {
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

/**
 * An ImageBitmap arrives premultiplied from the decoder and WebGL should take it as it is, but browsers disagree
 * on whether the flag below applies to it. So upload one half transparent white pixel and look at the result.
 */
export function needsPremultiplyFlag(gl: WebGLRenderingContext, dot: ImageBitmap) {
  const texture = gl.createTexture(), target = gl.createFramebuffer(), px = new Uint8Array(4);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dot);
  gl.bindFramebuffer(gl.FRAMEBUFFER, target);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  gl.deleteFramebuffer(target);
  gl.deleteTexture(texture);
  return px[0] > 150 && px[3] < 100;
}

const nearest = (list: number[], v: number) => list.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(list[b] - v) ? i : b), 0);

/** The three drawn poses of an axis (-1, 0, 1) define one smooth parabola per coordinate. */
function basisOf(d: Record<PoseKey, Float32Array>) {
  const half = (a: Float32Array, b: Float32Array, s: number) => a.map((v, i) => (v + s * b[i]) / 2);
  return [half(d.R, d.L, -1), half(d.R, d.L, 1), half(d.U, d.D, -1), half(d.U, d.D, 1)];
}

const turn = (r: number, px: number, py: number, dx: number, dy: number): Affine => {
  const c = Math.cos(r), s = Math.sin(r);
  return [c, s, -s, c, px - c * px + s * py + dx, py - s * px - c * py + dy];
};

function link(gl: WebGLRenderingContext, vs: string, fs: string) {
  const p = gl.createProgram()!;
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p) ?? "program");
  return p;
}
