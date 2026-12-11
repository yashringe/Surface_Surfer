// Surface label maps (one id per pixel) and curved-surface coordinate grids, decoded in the browser.

import type { UvGrid } from "./api";

export interface LabelMap {
  width: number;
  height: number;
  data: Uint8Array; // surface id per pixel, 0 = none
}

/** Decode the 8-bit label PNG exactly (no colour management, no premultiplication). */
export async function decodeLabels(pngB64: string): Promise<LabelMap> {
  const blob = await (await fetch(`data:image/png;base64,${pngB64}`)).blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = document.createElement("canvas");
  c.width = bmp.width;
  c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  const px = ctx.getImageData(0, 0, c.width, c.height).data;
  const data = new Uint8Array(c.width * c.height);
  for (let i = 0; i < data.length; i++) data[i] = px[i * 4];
  return { width: c.width, height: c.height, data };
}

/** Surface id under a full-image pixel. */
export function labelAt(m: LabelMap, imgW: number, imgH: number, x: number, y: number): number {
  const i = Math.min(m.height - 1, Math.max(0, Math.floor((y * m.height) / imgH)));
  const j = Math.min(m.width - 1, Math.max(0, Math.floor((x * m.width) / imgW)));
  return m.data[i * m.width + j];
}

// Distinct hues for unselected surfaces (golden-angle steps), as RGB 0..255.
function hue(id: number): [number, number, number] {
  const h = (id * 137.508) % 360;
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    return Math.round(255 * (0.55 - 0.45 * Math.max(-1, Math.min(k - 3, 9 - k, 1))));
  };
  return [f(0), f(8), f(4)];
}

/** Paint every surface: a faint tint and an outline each, the hovered one brighter and the
 * selected ones in solid blue, into `canvas` at label-map resolution. */
export function drawSurfaces(canvas: HTMLCanvasElement, m: LabelMap, selected: Set<number>, hover: number) {
  canvas.width = m.width;
  canvas.height = m.height;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(m.width, m.height);
  const px = img.data;
  const { width: w, height: h, data } = m;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const id = data[i];
      if (!id) continue;
      const edge =
        (x > 0 && data[i - 1] !== id) || (x < w - 1 && data[i + 1] !== id) ||
        (y > 0 && data[i - w] !== id) || (y < h - 1 && data[i + w] !== id);
      const sel = selected.has(id);
      const [r, g, b] = sel ? [40, 140, 255] : hue(id);
      let a = sel ? 0 : id === hover ? 95 : 38; // selected ones show through the refined mask tint
      if (edge) a = sel ? 230 : id === hover ? 255 : 150;
      const o = i * 4;
      px[o] = edge && !sel ? 255 : r;
      px[o + 1] = edge && !sel ? 255 : g;
      px[o + 2] = edge && !sel ? 255 : b;
      px[o + 3] = a;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export interface UvField {
  width: number;
  height: number;
  data: Float32Array; // (u, v) pairs
}

export function decodeUv(g: UvGrid): UvField {
  const bin = atob(g.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return { width: g.width, height: g.height, data: new Float32Array(bytes.buffer) };
}

/** Surface (u, v) at a full-image pixel, bilinear on the grid (grid cell centres at (j + 0.5) / scale). */
export function uvAt(f: UvField, imgW: number, imgH: number, x: number, y: number): [number, number] {
  const gx = Math.min(f.width - 1.001, Math.max(0, (x * f.width) / imgW - 0.5));
  const gy = Math.min(f.height - 1.001, Math.max(0, (y * f.height) / imgH - 0.5));
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const fx = gx - x0, fy = gy - y0;
  const at = (yy: number, xx: number, k: number) => f.data[(yy * f.width + xx) * 2 + k];
  const lerp = (k: number) =>
    (at(y0, x0, k) * (1 - fx) + at(y0, x0 + 1, k) * fx) * (1 - fy) +
    (at(y0 + 1, x0, k) * (1 - fx) + at(y0 + 1, x0 + 1, k) * fx) * fy;
  return [lerp(0), lerp(1)];
}
