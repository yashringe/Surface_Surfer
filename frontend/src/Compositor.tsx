import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { Anchor } from "./api";
import { invert3, toColumnMajor } from "./geometry";
import { foldUv, uvJump, type UvField } from "./surfaces";

export interface TextLayer {
  text: string;
  center: [number, number]; // surface coordinates (u, v)
  capHeight: number; // surface units
  rotation?: number; // degrees about the centre, clockwise as seen on the surface; 0 = upright
  colour: string; // #rrggbb
  opacity: number;
  fontFamily: string;
  fontWeight: number;
}

/** A freehand line drawn on the surface; points in surface coordinates (u, v). */
export interface Stroke {
  points: [number, number][];
  colour: string;
  width: number; // surface units
  opacity: number;
}

export interface CompositorHandle {
  exportPng(): Promise<Blob>;
}

/** Everything written on one surface. Finished surfaces keep theirs while the next is edited. */
export interface SurfaceEdit {
  id: number;
  mask: HTMLImageElement; // white = visible surface
  anchor: Anchor;
  layers: TextLayer[];
  strokes: Stroke[];
  uv: UvField | null; // curved surface: per-pixel coordinates instead of the homography
  wrap: number; // 0..1: fold strength for curved surfaces, 0.5 = as measured, 0 = ironed flat, 1 = doubled
}

/** Per-photo maps from the scene analysis, at the analysis resolution. */
export interface SceneMaps {
  relief: HTMLImageElement | HTMLCanvasElement; // 0.5 = average height, brighter = raised (fold relief from shading)
  normals: HTMLImageElement; // camera-space normals, (x, -y, -z) * 0.5 + 0.5
  depth: HTMLImageElement; // 16-bit depth: red high byte, green low byte, blue = valid
  shading: HTMLImageElement; // the light falling on each pixel (sRGB, 1 = brightest)
  K: number[][]; // camera intrinsics, full-resolution pixels
  depthRange: [number, number]; // metres, the range depth16 encodes
}

/** A light added to the scene: it brightens what it reaches and casts ray-traced shadows. */
export interface SceneLight {
  id: number;
  x: number; // image pixel the light hovers over
  y: number;
  pos: [number, number, number]; // camera space, metres
  colour: string; // #rrggbb
  intensity: number;
  reach: number; // metres: distance where the light falls to half strength
  shine: number; // 0..1, how glossy the lit surfaces look
  lift: number; // how far the light floats in front of the surface, as a share of its distance
}

export const MAX_LIGHTS = 8;
/** At full fold strength the relief moves the writing by up to this share of the photo's longer
 * side (at relief 0 or 1): the displacement-map look of a print riding over the folds. */
export const WRAP_SHIFT = 0.04;

interface Props {
  photo: HTMLImageElement;
  edits: SurfaceEdit[]; // painted in order, later ones over earlier ones
  scene?: SceneMaps | null;
  lights?: SceneLight[];
}

// Paint model, mirrored from backend/surfacetype/render.py:
//   E = luminance / surface_albedo          (light reaching each pixel, carries texture)
//   painted = paint_colour * illuminant * E
// Light is always read from the original photo, so paint over paint still shows the wall's
// texture and shading. Pixels without ink are copied unchanged from the previous pass.
const FRAG = `#version 300 es
precision highp float;
uniform sampler2D uPhoto, uBase, uMask, uInk, uRelief;
uniform highp sampler2D uUv; // curved: (u, v) per grid cell, RG32F, read with texelFetch
uniform int uCurved;
uniform int uBaseFlip;       // 1 when the base is an earlier pass (stored bottom-up)
uniform vec2 uUvSize;        // grid size
uniform float uJump;         // a step between grid cells this big is a fold's hidden edge
uniform float uWrap;         // fold relief shift, pixels at relief 1
uniform mat3 uHinv;          // image pixel -> surface (u, v)
uniform vec2 uImgSize, uSurfSize;
uniform vec3 uIllum;
uniform float uAlbedo;
out vec4 outColor;

vec3 toLin(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

void main() {
  vec2 xy = vec2(gl_FragCoord.x, uImgSize.y - gl_FragCoord.y);
  vec2 st = xy / uImgSize;
  vec4 photo = texture(uPhoto, st);
  vec4 base = texture(uBase, uBaseFlip == 1 ? vec2(st.x, 1.0 - st.y) : st);
  // On top of the 3D shape, the relief seen in the light and shade carries the writing a little
  // further over each fold, like a displacement map (smoothed, so letters bend but never tear).
  xy.y += uWrap * (texture(uRelief, st).r - 0.5);
  vec3 p = uHinv * vec3(xy, 1.0);
  vec2 uv = p.xy / p.z / uSurfSize;
  if (uCurved == 1) {
    // Bilinear by hand: 32-bit float textures are not filterable everywhere.
    vec2 g = clamp(xy * uUvSize / uImgSize - 0.5, vec2(0.0), uUvSize - 1.001);
    ivec2 i0 = ivec2(floor(g));
    vec2 f = g - vec2(i0);
    vec2 a00 = texelFetch(uUv, i0, 0).rg, a10 = texelFetch(uUv, i0 + ivec2(1, 0), 0).rg;
    vec2 a01 = texelFetch(uUv, i0 + ivec2(0, 1), 0).rg, a11 = texelFetch(uUv, i0 + ivec2(1, 1), 0).rg;
    uv = mix(mix(a00, a10, f.x), mix(a01, a11, f.x), f.y) / uSurfSize;
    // Across a fold's hidden edge take the nearer side whole: blending would smear the writing.
    float spread = max(max(distance(a00, a10), distance(a00, a01)), max(distance(a11, a10), distance(a11, a01)));
    if (spread > uJump) {
      // Split the four corners into a00's side and the other side, and take whichever side
      // holds most of the bilinear weight, blending within it. The edge then runs smoothly
      // through the cell instead of in grid-sized steps.
      vec4 wt = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
      vec4 sideA = vec4(1.0, step(distance(a10, a00), uJump), step(distance(a01, a00), uJump), step(distance(a11, a00), uJump));
      vec4 pick = dot(wt, sideA) >= 0.5 ? sideA : 1.0 - sideA;
      vec4 k = wt * pick;
      uv = (k.x * a00 + k.y * a10 + k.z * a01 + k.w * a11) / max(k.x + k.y + k.z + k.w, 1e-6) / uSurfSize;
    }
    p = vec3(uv, 1.0);
  }
  vec4 ink = texture(uInk, uv);   // rgb = paint colour (premultiplied), a = coverage * opacity
  float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0) * step(0.0, p.z);
  float a = ink.a * inside * texture(uMask, st).r;
  if (a <= 1e-4) { outColor = vec4(base.rgb, 1.0); return; }
  vec3 lin = toLin(photo.rgb);
  float E = clamp(dot(lin, vec3(0.2126, 0.7152, 0.0722)) / uAlbedo, 0.0, 1.5);
  // No paint reflects everything: even white ink keeps the fabric's light and shade instead of
  // burning out to flat white on the lit side of a fold.
  vec3 paint = 0.82 * toLin(ink.rgb / max(ink.a, 1e-4));
  vec3 painted = paint * uIllum * E;
  outColor = vec4(toSrgb(mix(toLin(base.rgb), painted, a)), 1.0);
}`;

// Painting with light. Every pixel becomes a 3D point (depth and camera) with a normal (the
// depth model's, bumped by the fold relief). Each light adds albedo * colour * (n . l) with
// distance falloff and a glossy highlight, and a ray marched from the point towards the light
// through the depth map decides whether something in between casts a shadow.
const LIGHT_FRAG = `#version 300 es
precision highp float;
uniform sampler2D uBase, uNormals, uDepth, uRelief, uShading;
uniform int uBaseFlip;
uniform vec2 uImgSize;
uniform vec4 uK;           // fx, fy, cx, cy (full-resolution pixels)
uniform vec2 uDepthRange;
uniform vec2 uMapSize;     // analysis-resolution size of the maps
uniform int uCount;
uniform vec3 uLPos[${8}];
uniform vec3 uLCol[${8}];
uniform float uLReach[${8}];
uniform float uLShine[${8}];
out vec4 outColor;

vec3 toLin(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

float depthAt(vec2 st) {
  vec4 c = texture(uDepth, st);
  float q = (floor(c.r * 255.0 + 0.5) * 256.0 + floor(c.g * 255.0 + 0.5)) / 65535.0;
  return mix(uDepthRange.x, uDepthRange.y, q);
}
bool validAt(vec2 st) { return texture(uDepth, st).b > 0.5; }

void main() {
  vec2 xy = vec2(gl_FragCoord.x, uImgSize.y - gl_FragCoord.y);
  vec2 st = xy / uImgSize;
  vec3 base = toLin(texture(uBase, uBaseFlip == 1 ? vec2(st.x, 1.0 - st.y) : st).rgb);
  if (uCount == 0 || !validAt(st)) { outColor = vec4(toSrgb(base), 1.0); return; }
  float d = depthAt(st);
  vec3 P = d * vec3((xy.x - uK.z) / uK.x, (xy.y - uK.w) / uK.y, 1.0);
  vec3 n = (texture(uNormals, st).rgb * 2.0 - 1.0) * vec3(1.0, -1.0, -1.0);
  vec2 e = 1.0 / uMapSize;
  float hx = texture(uRelief, st + vec2(2.0 * e.x, 0.0)).r - texture(uRelief, st - vec2(2.0 * e.x, 0.0)).r;
  float hy = texture(uRelief, st + vec2(0.0, 2.0 * e.y)).r - texture(uRelief, st - vec2(0.0, 2.0 * e.y)).r;
  n = normalize(n + vec3(-0.5 * hx, -0.5 * hy, 0.0)); // raised relief comes towards the camera (gently: the depth model already has the big folds)
  vec3 V = normalize(-P);
  // Albedo: the photo divided by the light already falling on it, so dark corners light up in
  // their own colour instead of staying dark.
  float sh = max(toLin(texture(uShading, st).rgb).g, 0.15);
  vec3 albedo = base / sh;
  albedo /= max(1.0, max(albedo.r, max(albedo.g, albedo.b))); // too bright: scale, keeping the hue
  vec3 add = vec3(0.0);
  for (int i = 0; i < ${8}; i++) {
    if (i >= uCount) break;
    vec3 Lv = uLPos[i] - P;
    float dist = length(Lv);
    vec3 L = Lv / dist;
    float ndl = dot(n, L);
    if (ndl <= 0.0) continue;
    float fall = 1.0 / (1.0 + (dist / uLReach[i]) * (dist / uLReach[i]));
    // Ray-traced shadow through the depth map, softened by how deep the blocker is.
    float lit = 1.0;
    for (int k = 2; k <= 40; k++) {
      vec3 Q = mix(P, uLPos[i], float(k) / 41.0);
      if (Q.z <= 0.01) break;
      vec2 q = vec2(uK.x * Q.x / Q.z + uK.z, uK.y * Q.y / Q.z + uK.w) / uImgSize;
      if (q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) break;
      if (!validAt(q)) continue;
      float gap = (Q.z - depthAt(q)) / Q.z;
      if (gap > 0.008 && gap < 0.25) lit = min(lit, 1.0 - smoothstep(0.008, 0.03, gap));
    }
    vec3 H = normalize(L + V);
    float spec = uLShine[i] * pow(max(dot(n, H), 0.0), 48.0) * 4.0;
    add += (albedo * ndl + vec3(spec)) * uLCol[i] * fall * lit;
  }
  outColor = vec4(toSrgb(base + add), 1.0);
}`;

const VERT = `#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }`;

/** Renders the photo with every surface's writing painted on, at full image resolution. */
export const Compositor = forwardRef<CompositorHandle, Props>(function Compositor({ photo, edits, scene = null, lights = [] }, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const gl = useRef<GL | null>(null);
  const inkCanvas = useRef<HTMLCanvasElement>(document.createElement("canvas"));

  // One-time GL setup per photo.
  useEffect(() => {
    const c = canvas.current!;
    c.width = photo.naturalWidth;
    c.height = photo.naturalHeight;
    const ctx = c.getContext("webgl2", { preserveDrawingBuffer: true, premultipliedAlpha: false });
    if (!ctx) throw new Error("WebGL2 is not available in this browser");
    const prog = link(ctx, VERT, FRAG);
    const lightProg = link(ctx, VERT, LIGHT_FRAG);
    const buf = ctx.createBuffer();
    ctx.bindBuffer(ctx.ARRAY_BUFFER, buf);
    ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), ctx.STATIC_DRAW);
    ctx.enableVertexAttribArray(0); // "pos" is bound to location 0 in both programs
    ctx.vertexAttribPointer(0, 2, ctx.FLOAT, false, 0, 0);
    // Two offscreen targets: each surface's pass reads the previous result and writes the other.
    const targets = [0, 1].map(() => renderTarget(ctx, c.width, c.height));
    const blank = floatTexture(ctx, { width: 1, height: 1, data: new Float32Array(2) });
    const grey = ctx.createTexture()!;
    ctx.bindTexture(ctx.TEXTURE_2D, grey);
    ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA, 1, 1, 0, ctx.RGBA, ctx.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
    for (const p of [ctx.TEXTURE_MIN_FILTER, ctx.TEXTURE_MAG_FILTER]) ctx.texParameteri(ctx.TEXTURE_2D, p, ctx.NEAREST);
    gl.current = { ctx, prog, lightProg, photo: texture(ctx, photo, false), blank, grey, targets, cache: new Map(), scene: null };
    return () => {
      // Free GPU memory but keep the context: React may mount this effect twice (StrictMode),
      // and a canvas hands back the same, now unusable, context after loseContext().
      const g = gl.current;
      if (g) {
        g.cache.forEach((e) => freeEdit(ctx, e));
        ctx.deleteTexture(g.photo);
        ctx.deleteTexture(g.blank);
        ctx.deleteTexture(g.grey);
        if (g.scene) Object.values(g.scene.tex).forEach((t) => ctx.deleteTexture(t));
        g.targets.forEach((t) => {
          ctx.deleteFramebuffer(t.fb);
          ctx.deleteTexture(t.tex);
        });
      }
      ctx.deleteProgram(prog);
      ctx.deleteProgram(lightProg);
      ctx.deleteBuffer(buf);
      gl.current = null;
    };
  }, [photo]);

  // The scene maps: relief for fold following, depth and normals for lighting.
  useEffect(() => {
    const g = gl.current;
    if (!g) return;
    if (g.scene) Object.values(g.scene.tex).forEach((t) => g.ctx.deleteTexture(t));
    g.scene = scene
      ? {
          maps: scene,
          tex: {
            relief: texture(g.ctx, scene.relief, false, true),
            normals: texture(g.ctx, scene.normals, false, true),
            depth: texture(g.ctx, scene.depth, false), // never interpolate the packed bytes
            shading: texture(g.ctx, scene.shading, false, true),
          },
        }
      : null;
  }, [scene, photo]);

  // Redraw whenever any surface's writing or a light changes; only changed surfaces are re-uploaded.
  useEffect(() => {
    const g = gl.current;
    if (!g) return;
    sync(g, edits, inkCanvas.current);
    render(g, edits, lights);
  }, [edits, photo, scene, lights]);

  useImperativeHandle(ref, () => ({
    exportPng: () =>
      new Promise<Blob>((resolve, reject) => {
        if (gl.current) render(gl.current, edits, lights);
        canvas.current!.toBlob((b) => (b ? resolve(b) : reject(new Error("export failed"))), "image/png");
      }),
  }));

  return <canvas ref={canvas} className="compositor" />;
});

interface EditTextures {
  mask: HTMLImageElement;
  maskTex: WebGLTexture;
  uv: UvField | null;
  uvTex: WebGLTexture | null;
  jump: number;
  inkKey: [TextLayer[], Stroke[], number, number];
  inkTex: WebGLTexture;
}

interface GL {
  ctx: WebGL2RenderingContext;
  prog: WebGLProgram;
  lightProg: WebGLProgram;
  photo: WebGLTexture;
  blank: WebGLTexture;
  grey: WebGLTexture;
  scene: { maps: SceneMaps; tex: Record<"relief" | "normals" | "depth" | "shading", WebGLTexture> } | null;
  targets: { fb: WebGLFramebuffer; tex: WebGLTexture }[];
  cache: Map<number, EditTextures>;
}

function freeEdit(ctx: WebGL2RenderingContext, e: EditTextures) {
  ctx.deleteTexture(e.maskTex);
  ctx.deleteTexture(e.inkTex);
  if (e.uvTex) ctx.deleteTexture(e.uvTex);
}

/** Bring the GPU copies of every surface up to date, re-uploading only what changed. */
function sync(g: GL, edits: SurfaceEdit[], ink: HTMLCanvasElement) {
  const { ctx, cache } = g;
  const live = new Set(edits.map((e) => e.id));
  for (const [id, e] of cache) {
    if (!live.has(id)) {
      freeEdit(ctx, e);
      cache.delete(id);
    }
  }
  for (const e of edits) {
    let c = cache.get(e.id);
    const uv = e.uv ? foldUv(e.uv, 2 * e.wrap) : null;
    const inkKey: EditTextures["inkKey"] = [e.layers, e.strokes, e.anchor.size[0], e.anchor.size[1]];
    if (!c) {
      c = {
        mask: e.mask,
        maskTex: texture(ctx, e.mask, false),
        uv,
        uvTex: uv ? floatTexture(ctx, uv) : null,
        jump: uv ? uvJump(uv) : 1e9,
        inkKey,
        inkTex: texture(ctx, drawInk(ink, e.anchor, e.layers, e.strokes), true),
      };
      cache.set(e.id, c);
      continue;
    }
    if (c.mask !== e.mask) {
      ctx.deleteTexture(c.maskTex);
      c.maskTex = texture(ctx, e.mask, false);
      c.mask = e.mask;
    }
    if (c.uv !== uv) {
      if (c.uvTex) ctx.deleteTexture(c.uvTex);
      c.uvTex = uv ? floatTexture(ctx, uv) : null;
      c.jump = uv ? uvJump(uv) : 1e9;
      c.uv = uv;
    }
    if (inkKey.some((k, i) => k !== c!.inkKey[i])) {
      ctx.deleteTexture(c.inkTex);
      c.inkTex = texture(ctx, drawInk(ink, e.anchor, e.layers, e.strokes), true);
      c.inkKey = inkKey;
    }
  }
}

function render(g: GL, edits: SurfaceEdit[], lights: SceneLight[]) {
  const { ctx } = g;
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.viewport(0, 0, w, h);
  const lit = g.scene && lights.length > 0;
  // One pass per surface, then one for the lights; each reads the previous pass's result.
  const passes = edits.length + (lit ? 1 : 0);
  const target = (i: number) => (i === passes - 1 ? null : g.targets[i % 2].fb);
  const baseOf = (i: number) => (i === 0 ? g.photo : g.targets[(i - 1) % 2].tex);

  const prog = g.prog;
  ctx.useProgram(prog);
  let u = (n: string) => ctx.getUniformLocation(prog, n);
  const bind = (unit: number, name: string, t: WebGLTexture) => {
    ctx.activeTexture(ctx.TEXTURE0 + unit);
    ctx.bindTexture(ctx.TEXTURE_2D, t);
    ctx.uniform1i(u(name), unit);
  };
  ctx.uniform2f(u("uImgSize"), w, h);
  bind(0, "uPhoto", g.photo);
  bind(5, "uRelief", g.scene?.tex.relief ?? g.grey);
  ctx.uniform1f(u("uWrap"), 0);
  if (passes === 0) {
    // Nothing written yet: a pass with no ink copies the photo.
    bind(1, "uBase", g.photo);
    ctx.uniform1i(u("uBaseFlip"), 0);
    bind(2, "uMask", g.photo);
    bind(3, "uInk", g.blank);
    bind(4, "uUv", g.blank);
    ctx.uniform1i(u("uCurved"), 0);
    ctx.uniformMatrix3fv(u("uHinv"), false, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    ctx.uniform2f(u("uSurfSize"), 1e-6, 1e-6); // every pixel falls outside the surface
    ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
    ctx.drawArrays(ctx.TRIANGLES, 0, 3);
    return;
  }
  edits.forEach((e, i) => {
    const c = g.cache.get(e.id)!;
    bind(1, "uBase", baseOf(i));
    ctx.uniform1i(u("uBaseFlip"), i === 0 ? 0 : 1);
    bind(2, "uMask", c.maskTex);
    bind(3, "uInk", c.inkTex);
    bind(4, "uUv", c.uvTex ?? g.blank);
    ctx.uniform1i(u("uCurved"), c.uvTex ? 1 : 0);
    ctx.uniform2f(u("uUvSize"), e.uv?.width ?? 1, e.uv?.height ?? 1);
    ctx.uniform1f(u("uJump"), c.jump);
    ctx.uniform1f(u("uWrap"), g.scene && e.uv ? e.wrap * WRAP_SHIFT * Math.max(w, h) : 0);
    ctx.uniformMatrix3fv(u("uHinv"), false, toColumnMajor(invert3(e.anchor.homography)));
    ctx.uniform2f(u("uSurfSize"), e.anchor.size[0], e.anchor.size[1]);
    ctx.uniform3fv(u("uIllum"), e.anchor.appearance.illuminant);
    ctx.uniform1f(u("uAlbedo"), e.anchor.appearance.surface_albedo);
    ctx.bindFramebuffer(ctx.FRAMEBUFFER, target(i));
    ctx.drawArrays(ctx.TRIANGLES, 0, 3);
  });

  if (lit && g.scene) {
    const lp = g.lightProg;
    ctx.useProgram(lp);
    u = (n: string) => ctx.getUniformLocation(lp, n);
    const i = passes - 1;
    bind(0, "uBase", baseOf(i));
    ctx.uniform1i(u("uBaseFlip"), i === 0 ? 0 : 1);
    bind(1, "uNormals", g.scene.tex.normals);
    bind(2, "uDepth", g.scene.tex.depth);
    bind(3, "uRelief", g.scene.tex.relief);
    bind(4, "uShading", g.scene.tex.shading);
    const m = g.scene.maps;
    ctx.uniform2f(u("uImgSize"), w, h);
    ctx.uniform4f(u("uK"), m.K[0][0], m.K[1][1], m.K[0][2], m.K[1][2]);
    ctx.uniform2f(u("uDepthRange"), m.depthRange[0], m.depthRange[1]);
    ctx.uniform2f(u("uMapSize"), m.normals.naturalWidth, m.normals.naturalHeight);
    const ls = lights.slice(0, MAX_LIGHTS);
    ctx.uniform1i(u("uCount"), ls.length);
    if (ls.length) {
      ctx.uniform3fv(u("uLPos[0]"), ls.flatMap((l) => l.pos));
      ctx.uniform3fv(u("uLCol[0]"), ls.flatMap((l) => hexToLinear(l.colour).map((c) => c * l.intensity)));
      ctx.uniform1fv(u("uLReach[0]"), ls.map((l) => l.reach));
      ctx.uniform1fv(u("uLShine[0]"), ls.map((l) => l.shine));
    }
    ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
    ctx.drawArrays(ctx.TRIANGLES, 0, 3);
  }
  ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
}

function hexToLinear(hex: string): [number, number, number] {
  const v = parseInt(hex.replace("#", ""), 16);
  const c = [(v >> 16) & 255, (v >> 8) & 255, v & 255].map((x) => x / 255);
  return c.map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)) as [number, number, number];
}

function renderTarget(ctx: WebGL2RenderingContext, w: number, h: number) {
  const tex = ctx.createTexture()!;
  ctx.bindTexture(ctx.TEXTURE_2D, tex);
  ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA8, w, h, 0, ctx.RGBA, ctx.UNSIGNED_BYTE, null);
  for (const p of [ctx.TEXTURE_MIN_FILTER, ctx.TEXTURE_MAG_FILTER]) ctx.texParameteri(ctx.TEXTURE_2D, p, ctx.NEAREST);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  const fb = ctx.createFramebuffer()!;
  ctx.bindFramebuffer(ctx.FRAMEBUFFER, fb);
  ctx.framebufferTexture2D(ctx.FRAMEBUFFER, ctx.COLOR_ATTACHMENT0, ctx.TEXTURE_2D, tex, 0);
  ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
  return { fb, tex };
}

/** Lays text and drawing out on a surface-space canvas: (u, v) maps linearly to canvas pixels. */
function drawInk(c: HTMLCanvasElement, anchor: Anchor, layers: TextLayer[], strokes: Stroke[]): HTMLCanvasElement {
  const ppu = 2048 / anchor.size[0];
  c.width = 2048;
  c.height = Math.max(8, Math.min(4096, Math.round(anchor.size[1] * ppu)));
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, c.width, c.height);
  for (const l of layers) {
    if (!l.text.trim()) continue;
    // Size the font so the capital "H" is exactly capHeight tall.
    // Canvas font shorthand: weight before size, family last (an invalid string is ignored).
    ctx.font = `${l.fontWeight} 100px ${l.fontFamily}`;
    const capAt100 = ctx.measureText("H").actualBoundingBoxAscent || 72;
    const px = (100 * l.capHeight * ppu) / capAt100;
    ctx.font = `${l.fontWeight} ${px}px ${l.fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.globalAlpha = l.opacity;
    ctx.fillStyle = l.colour;
    const m = ctx.measureText(l.text);
    const capH = m.actualBoundingBoxAscent;
    // Rotated on the surface itself, so a turned word still follows the folds and perspective.
    ctx.save();
    ctx.translate(l.center[0] * ppu, l.center[1] * ppu);
    ctx.rotate(((l.rotation ?? 0) * Math.PI) / 180);
    ctx.fillText(l.text, 0, capH / 2);
    ctx.restore();
  }
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const st of strokes) {
    if (st.points.length === 0) continue;
    ctx.globalAlpha = st.opacity;
    ctx.strokeStyle = st.colour;
    ctx.fillStyle = st.colour;
    ctx.lineWidth = Math.max(1, st.width * ppu);
    ctx.beginPath();
    const [x0, y0] = st.points[0];
    if (st.points.length === 1) {
      ctx.arc(x0 * ppu, y0 * ppu, ctx.lineWidth / 2, 0, 2 * Math.PI);
      ctx.fill();
      continue;
    }
    ctx.moveTo(x0 * ppu, y0 * ppu);
    for (const [x, y] of st.points.slice(1)) ctx.lineTo(x * ppu, y * ppu);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  return c;
}

function floatTexture(ctx: WebGL2RenderingContext, f: UvField): WebGLTexture {
  const t = ctx.createTexture()!;
  ctx.bindTexture(ctx.TEXTURE_2D, t);
  ctx.pixelStorei(ctx.UNPACK_ALIGNMENT, 1);
  ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RG32F, f.width, f.height, 0, ctx.RG, ctx.FLOAT, f.data);
  ctx.pixelStorei(ctx.UNPACK_ALIGNMENT, 4);
  for (const p of [ctx.TEXTURE_MIN_FILTER, ctx.TEXTURE_MAG_FILTER]) ctx.texParameteri(ctx.TEXTURE_2D, p, ctx.NEAREST);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  return t;
}

function texture(ctx: WebGL2RenderingContext, src: TexImageSource, mipmaps: boolean, linear = false): WebGLTexture {
  const t = ctx.createTexture()!;
  ctx.bindTexture(ctx.TEXTURE_2D, t);
  ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, mipmaps); // ink: premultiplied for clean mip edges
  ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA, ctx.RGBA, ctx.UNSIGNED_BYTE, src);
  ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MAG_FILTER, mipmaps || linear ? ctx.LINEAR : ctx.NEAREST);
  if (mipmaps) {
    // Mipmaps antialias the text however strongly perspective shrinks it.
    ctx.generateMipmap(ctx.TEXTURE_2D);
    ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, ctx.LINEAR_MIPMAP_LINEAR);
    const aniso = ctx.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) ctx.texParameterf(ctx.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  } else {
    ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, linear ? ctx.LINEAR : ctx.NEAREST);
  }
  return t;
}

function link(ctx: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const p = ctx.createProgram()!;
  ctx.bindAttribLocation(p, 0, "pos");
  for (const [type, src] of [[ctx.VERTEX_SHADER, vs], [ctx.FRAGMENT_SHADER, fs]] as const) {
    const s = ctx.createShader(type)!;
    ctx.shaderSource(s, src);
    ctx.compileShader(s);
    if (!ctx.getShaderParameter(s, ctx.COMPILE_STATUS))
      throw new Error(`shader compile failed: ${ctx.getShaderInfoLog(s) || (ctx.isContextLost() ? "WebGL context lost" : "no log")}`);
    ctx.attachShader(p, s);
  }
  ctx.linkProgram(p);
  if (!ctx.getProgramParameter(p, ctx.LINK_STATUS)) throw new Error(ctx.getProgramInfoLog(p) ?? "link error");
  return p;
}
