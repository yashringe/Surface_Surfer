import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { Anchor } from "./api";
import { invert3, toColumnMajor } from "./geometry";
import type { UvField } from "./surfaces";

export interface TextLayer {
  text: string;
  center: [number, number]; // surface coordinates (u, v)
  capHeight: number; // surface units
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
}

interface Props {
  photo: HTMLImageElement;
  edits: SurfaceEdit[]; // painted in order, later ones over earlier ones
}

// Paint model, mirrored from backend/surfacetype/render.py:
//   E = luminance / surface_albedo          (light reaching each pixel, carries texture)
//   painted = paint_colour * illuminant * E
// Light is always read from the original photo, so paint over paint still shows the wall's
// texture and shading. Pixels without ink are copied unchanged from the previous pass.
const FRAG = `#version 300 es
precision highp float;
uniform sampler2D uPhoto, uBase, uMask, uInk;
uniform highp sampler2D uUv; // curved: (u, v) per grid cell, RG32F, read with texelFetch
uniform int uCurved;
uniform int uBaseFlip;       // 1 when the base is an earlier pass (stored bottom-up)
uniform vec2 uUvSize;        // grid size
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
    p = vec3(uv, 1.0);
  }
  vec4 ink = texture(uInk, uv);   // rgb = paint colour (premultiplied), a = coverage * opacity
  float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0) * step(0.0, p.z);
  float a = ink.a * inside * texture(uMask, st).r;
  if (a <= 1e-4) { outColor = vec4(base.rgb, 1.0); return; }
  vec3 lin = toLin(photo.rgb);
  float E = clamp(dot(lin, vec3(0.2126, 0.7152, 0.0722)) / uAlbedo, 0.0, 1.5);
  vec3 paint = toLin(ink.rgb / max(ink.a, 1e-4));
  vec3 painted = paint * uIllum * E;
  outColor = vec4(toSrgb(mix(toLin(base.rgb), painted, a)), 1.0);
}`;

const VERT = `#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }`;

/** Renders the photo with every surface's writing painted on, at full image resolution. */
export const Compositor = forwardRef<CompositorHandle, Props>(function Compositor({ photo, edits }, ref) {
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
    const buf = ctx.createBuffer();
    ctx.bindBuffer(ctx.ARRAY_BUFFER, buf);
    ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), ctx.STATIC_DRAW);
    const loc = ctx.getAttribLocation(prog, "pos");
    ctx.enableVertexAttribArray(loc);
    ctx.vertexAttribPointer(loc, 2, ctx.FLOAT, false, 0, 0);
    // Two offscreen targets: each surface's pass reads the previous result and writes the other.
    const targets = [0, 1].map(() => renderTarget(ctx, c.width, c.height));
    const blank = floatTexture(ctx, { width: 1, height: 1, data: new Float32Array(2) });
    gl.current = { ctx, prog, photo: texture(ctx, photo, false), blank, targets, cache: new Map() };
    return () => {
      // Free GPU memory but keep the context: React may mount this effect twice (StrictMode),
      // and a canvas hands back the same, now unusable, context after loseContext().
      const g = gl.current;
      if (g) {
        g.cache.forEach((e) => freeEdit(ctx, e));
        ctx.deleteTexture(g.photo);
        ctx.deleteTexture(g.blank);
        g.targets.forEach((t) => {
          ctx.deleteFramebuffer(t.fb);
          ctx.deleteTexture(t.tex);
        });
      }
      ctx.deleteProgram(prog);
      ctx.deleteBuffer(buf);
      gl.current = null;
    };
  }, [photo]);

  // Redraw whenever any surface's writing changes; only changed surfaces are re-uploaded.
  useEffect(() => {
    const g = gl.current;
    if (!g) return;
    sync(g, edits, inkCanvas.current);
    render(g, edits);
  }, [edits, photo]);

  useImperativeHandle(ref, () => ({
    exportPng: () =>
      new Promise<Blob>((resolve, reject) => {
        if (gl.current) render(gl.current, edits);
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
  inkKey: [TextLayer[], Stroke[], number, number];
  inkTex: WebGLTexture;
}

interface GL {
  ctx: WebGL2RenderingContext;
  prog: WebGLProgram;
  photo: WebGLTexture;
  blank: WebGLTexture;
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
    const inkKey: EditTextures["inkKey"] = [e.layers, e.strokes, e.anchor.size[0], e.anchor.size[1]];
    if (!c) {
      c = {
        mask: e.mask,
        maskTex: texture(ctx, e.mask, false),
        uv: e.uv,
        uvTex: e.uv ? floatTexture(ctx, e.uv) : null,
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
    if (c.uv !== e.uv) {
      if (c.uvTex) ctx.deleteTexture(c.uvTex);
      c.uvTex = e.uv ? floatTexture(ctx, e.uv) : null;
      c.uv = e.uv;
    }
    if (inkKey.some((k, i) => k !== c!.inkKey[i])) {
      ctx.deleteTexture(c.inkTex);
      c.inkTex = texture(ctx, drawInk(ink, e.anchor, e.layers, e.strokes), true);
      c.inkKey = inkKey;
    }
  }
}

function render(g: GL, edits: SurfaceEdit[]) {
  const { ctx, prog } = g;
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.viewport(0, 0, w, h);
  ctx.useProgram(prog);
  const u = (n: string) => ctx.getUniformLocation(prog, n);
  const bind = (unit: number, name: string, t: WebGLTexture) => {
    ctx.activeTexture(ctx.TEXTURE0 + unit);
    ctx.bindTexture(ctx.TEXTURE_2D, t);
    ctx.uniform1i(u(name), unit);
  };
  ctx.uniform2f(u("uImgSize"), w, h);
  bind(0, "uPhoto", g.photo);
  if (edits.length === 0) {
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
    const last = i === edits.length - 1;
    bind(1, "uBase", i === 0 ? g.photo : g.targets[(i - 1) % 2].tex);
    ctx.uniform1i(u("uBaseFlip"), i === 0 ? 0 : 1);
    bind(2, "uMask", c.maskTex);
    bind(3, "uInk", c.inkTex);
    bind(4, "uUv", c.uvTex ?? g.blank);
    ctx.uniform1i(u("uCurved"), c.uvTex ? 1 : 0);
    ctx.uniform2f(u("uUvSize"), e.uv?.width ?? 1, e.uv?.height ?? 1);
    ctx.uniformMatrix3fv(u("uHinv"), false, toColumnMajor(invert3(e.anchor.homography)));
    ctx.uniform2f(u("uSurfSize"), e.anchor.size[0], e.anchor.size[1]);
    ctx.uniform3fv(u("uIllum"), e.anchor.appearance.illuminant);
    ctx.uniform1f(u("uAlbedo"), e.anchor.appearance.surface_albedo);
    ctx.bindFramebuffer(ctx.FRAMEBUFFER, last ? null : g.targets[i % 2].fb);
    ctx.drawArrays(ctx.TRIANGLES, 0, 3);
  });
  ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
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
    ctx.fillText(l.text, l.center[0] * ppu, l.center[1] * ppu + capH / 2);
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

function texture(ctx: WebGL2RenderingContext, src: TexImageSource, mipmaps: boolean): WebGLTexture {
  const t = ctx.createTexture()!;
  ctx.bindTexture(ctx.TEXTURE_2D, t);
  ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, mipmaps); // ink: premultiplied for clean mip edges
  ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA, ctx.RGBA, ctx.UNSIGNED_BYTE, src);
  ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MAG_FILTER, mipmaps ? ctx.LINEAR : ctx.NEAREST);
  if (mipmaps) {
    // Mipmaps antialias the text however strongly perspective shrinks it.
    ctx.generateMipmap(ctx.TEXTURE_2D);
    ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, ctx.LINEAR_MIPMAP_LINEAR);
    const aniso = ctx.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) ctx.texParameterf(ctx.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  } else {
    ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, ctx.NEAREST);
  }
  return t;
}

function link(ctx: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const p = ctx.createProgram()!;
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
