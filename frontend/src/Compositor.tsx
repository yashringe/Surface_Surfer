import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { Anchor } from "./api";
import { invert3, toColumnMajor } from "./geometry";

export interface TextLayer {
  text: string;
  center: [number, number]; // surface coordinates (u, v)
  capHeight: number; // surface units
  colour: string; // #rrggbb
  opacity: number;
  fontFamily: string;
  fontWeight: number;
}

export interface CompositorHandle {
  exportPng(): Promise<Blob>;
}

interface Props {
  photo: HTMLImageElement;
  mask: HTMLImageElement; // white = visible surface
  anchor: Anchor;
  layers: TextLayer[];
}

// Paint model, mirrored from backend/surfacetype/render.py:
//   E = luminance / surface_albedo          (light reaching each pixel, carries texture)
//   painted = paint_colour * illuminant * E
// Pixels without ink are copied unchanged.
const FRAG = `#version 300 es
precision highp float;
uniform sampler2D uPhoto, uMask, uInk;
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
  vec3 p = uHinv * vec3(xy, 1.0);
  vec2 uv = p.xy / p.z / uSurfSize;
  vec4 ink = texture(uInk, uv);   // rgb = paint colour (premultiplied), a = coverage * opacity
  float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0) * step(0.0, p.z);
  float a = ink.a * inside * texture(uMask, st).r;
  if (a <= 1e-4) { outColor = photo; return; }
  vec3 lin = toLin(photo.rgb);
  float E = clamp(dot(lin, vec3(0.2126, 0.7152, 0.0722)) / uAlbedo, 0.0, 1.5);
  vec3 paint = toLin(ink.rgb / max(ink.a, 1e-4));
  vec3 painted = paint * uIllum * E;
  outColor = vec4(toSrgb(mix(lin, painted, a)), 1.0);
}`;

const VERT = `#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }`;

/** Renders the photo with text painted onto the anchored surface, at full image resolution. */
export const Compositor = forwardRef<CompositorHandle, Props>(function Compositor({ photo, mask, anchor, layers }, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const gl = useRef<{ ctx: WebGL2RenderingContext; prog: WebGLProgram; tex: Record<string, WebGLTexture> } | null>(null);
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
    gl.current = { ctx, prog, tex: { photo: texture(ctx, photo, false) } };
    return () => {
      // Free GPU memory but keep the context: React may mount this effect twice (StrictMode),
      // and a canvas hands back the same, now unusable, context after loseContext().
      Object.values(gl.current?.tex ?? {}).forEach((t) => ctx.deleteTexture(t));
      ctx.deleteProgram(prog);
      ctx.deleteBuffer(buf);
      gl.current = null;
    };
  }, [photo]);

  useEffect(() => {
    const g = gl.current;
    if (!g) return;
    if (g.tex.mask) g.ctx.deleteTexture(g.tex.mask);
    g.tex.mask = texture(g.ctx, mask, false);
  }, [mask, photo]);

  // Redraw whenever the text or the surface changes.
  useEffect(() => {
    const g = gl.current;
    if (!g || !g.tex.mask) return;
    const ink = drawInk(inkCanvas.current, anchor, layers);
    if (g.tex.ink) g.ctx.deleteTexture(g.tex.ink);
    g.tex.ink = texture(g.ctx, ink, true);
    render(g, anchor);
  }, [anchor, layers, mask, photo]);

  useImperativeHandle(ref, () => ({
    exportPng: () =>
      new Promise<Blob>((resolve, reject) => {
        if (gl.current) render(gl.current, anchor);
        canvas.current!.toBlob((b) => (b ? resolve(b) : reject(new Error("export failed"))), "image/png");
      }),
  }));

  return <canvas ref={canvas} className="compositor" />;
});

function render(g: { ctx: WebGL2RenderingContext; prog: WebGLProgram; tex: Record<string, WebGLTexture> }, anchor: Anchor) {
  const { ctx, prog, tex } = g;
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.viewport(0, 0, w, h);
  ctx.useProgram(prog);
  const u = (n: string) => ctx.getUniformLocation(prog, n);
  ["photo", "mask", "ink"].forEach((name, i) => {
    ctx.activeTexture(ctx.TEXTURE0 + i);
    ctx.bindTexture(ctx.TEXTURE_2D, tex[name]);
    ctx.uniform1i(u(`u${name[0].toUpperCase()}${name.slice(1)}`), i);
  });
  ctx.uniformMatrix3fv(u("uHinv"), false, toColumnMajor(invert3(anchor.homography)));
  ctx.uniform2f(u("uImgSize"), w, h);
  ctx.uniform2f(u("uSurfSize"), anchor.size[0], anchor.size[1]);
  ctx.uniform3fv(u("uIllum"), anchor.appearance.illuminant);
  ctx.uniform1f(u("uAlbedo"), anchor.appearance.surface_albedo);
  ctx.drawArrays(ctx.TRIANGLES, 0, 3);
}

/** Lays the text out on a surface-space canvas: (u, v) maps linearly to canvas pixels. */
function drawInk(c: HTMLCanvasElement, anchor: Anchor, layers: TextLayer[]): HTMLCanvasElement {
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
  ctx.globalAlpha = 1;
  return c;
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
