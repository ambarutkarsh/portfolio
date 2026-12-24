const HEAD = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
`;

export const LAYER_VERT = `
attribute vec2 p; attribute vec3 a; attribute vec3 b; attribute vec3 c;
uniform mat3 m; varying vec3 va; varying vec3 vb; varying vec3 vc;
void main(){ vec3 q = m * vec3(p, 1.0); gl_Position = vec4(q.xy, 0.0, 1.0); va = a; vb = b; vc = c; }`;

/**
 * Blends up to three drawings of the same surface.
 * a/b/c: xy = where to look in the atlas, z = distance to that drawing's outline in half px (positive inside).
 */
export const LAYER_FRAG = `${HEAD}
uniform sampler2D t; uniform vec3 w; uniform vec4 ra; uniform vec4 rb; uniform vec4 rc; uniform float k; uniform float e; uniform float g;
varying vec3 va; varying vec3 vb; varying vec3 vc;
vec4 s(vec2 u, vec4 r){ vec2 i = step(r.xy, u) * step(u, r.zw); return texture2D(t, u, -0.6) * (i.x * i.y); }
void main(){
  vec4 o = s(va.xy, ra) * w.x;
  if (w.y > 0.0) o += s(vb.xy, rb) * w.y;
  if (w.z > 0.0) o += s(vc.xy, rc) * w.z;
  float edge = o.a;
  if (e > 0.0) {
    // Where the outlines of two drawings disagree, averaging them would leave a see-through ghost.
    // There the outline itself is interpolated instead, so the silhouette stays solid while it morphs.
    float d = dot(vec3(va.z, vb.z, vc.z), w);
    float spread = dot(abs(vec3(va.z, vb.z, vc.z) - d), w);
    edge = mix(o.a, clamp(d * e + 0.5, 0.0, 1.0), smoothstep(1.2, 3.6, spread));
  }
  gl_FragColor = o * (o.a > 0.004 ? edge / o.a : 0.0) * k + g;
}`;

/** p.xy = drawing px, p.z = opacity that survives */
export const FADE_VERT = `
attribute vec3 p; uniform mat3 m; varying float v;
void main(){ vec3 q = m * vec3(p.xy, 1.0); gl_Position = vec4(q.xy, 0.0, 1.0); v = p.z; }`;
export const FADE_FRAG = `${HEAD}
varying float v; void main(){ gl_FragColor = vec4(v); }`;

export const STEAM_VERT = `
attribute vec3 p; uniform mat3 m; uniform vec4 b; varying vec2 u;
void main(){ u = p.xy; vec3 q = m * vec3(b.xy + p.xy * b.zw, 1.0); gl_Position = vec4(q.xy, 0.0, 1.0); }`;
/** three thin curling wisps, like the ones in the drawing. u.y runs upwards from the cup */
export const STEAM_FRAG = `${HEAD}
varying vec2 u; uniform float t; uniform float k;
float wisp(float x, float y, float s, float lean){
  float c = lean * y + 0.105 * y * sin(5.2 * y - 1.15 * t + s) + 0.05 * sin(9.0 * y - 1.9 * t + s * 2.7) * smoothstep(0.0, 0.4, y);
  float w = mix(0.022, 0.075, y) * (0.8 + 0.35 * sin(7.0 * y - 1.4 * t + s * 1.7));
  float d = (x - c) / w;
  return exp(-d * d) * smoothstep(0.0, 0.16, y) * (1.0 - smoothstep(0.42, 0.98, y));
}
void main(){
  float a = wisp(u.x + 0.10, u.y, 0.0, 0.03) * 0.8 + wisp(u.x - 0.09, u.y * 1.12, 2.1, 0.09) * 0.65 + wisp(u.x + 0.01, u.y * 1.3, 4.4, -0.05) * 0.45;
  a = min(a, 1.0) * k;
  gl_FragColor = vec4(vec3(0.985, 0.975, 0.96) * a, a);
}`;
