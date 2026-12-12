// Thin typed client for the SurfaceType analysis service (proxied at /api by Vite).

export interface ImageMeta {
  id: string;
  width: number;
  height: number;
}

export interface VanishingPoint {
  kind: "vertical" | "horizontal";
  finite: boolean;
  xy: [number, number];
  segments: number;
  strength_px: number;
}

export interface Analysis {
  version: number;
  image: ImageMeta;
  analysis_size: { width: number; height: number; scale: number };
  camera: { intrinsics: number[][]; hfov_deg: number };
  geometry: {
    source: string;
    metric: boolean;
    notes: string[];
    depth_range_m: [number, number] | null;
    mean_confidence: number;
    depth16_range_m?: [number, number];
  };
  intrinsics: { source: string };
  lines: { segments: number; vanishing_points: VanishingPoint[] };
  segmenter: string;
  layers: string[];
  timings_ms: Record<string, number>;
}

export interface ClickPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface MaskResult {
  mask_png: string;
  bbox: [number, number, number, number] | null;
  area_px: number;
  score: number;
  source: string;
  label: string | null;
  /** The surfaces this mask is made of, when it was picked from them. */
  surface_ids?: number[] | null;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((r) => json<{ models: Record<string, string> }>(r)),

  upload(file: File): Promise<ImageMeta> {
    const body = new FormData();
    body.append("file", file);
    return fetch("/api/images", { method: "POST", body }).then((r) => json<ImageMeta>(r));
  },

  analyze: (id: string) => fetch(`/api/images/${id}/analyze`, { method: "POST" }).then((r) => json<Analysis>(r)),

  segment(id: string, points: ClickPoint[], box?: [number, number, number, number]): Promise<MaskResult> {
    return fetch(`/api/images/${id}/segment`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points, box: box ?? null }),
    }).then((r) => json<MaskResult>(r));
  },

  propose(id: string, concept: string): Promise<MaskResult[]> {
    return fetch(`/api/images/${id}/propose`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ concept, max_results: 5 }),
    }).then((r) => json<MaskResult[]>(r));
  },

  surfaces: (id: string) => fetch(`/api/images/${id}/surfaces`).then((r) => json<Surfaces>(r)),

  /** The chosen surfaces, edges snapped to the photo, then each click adds (1) or cuts out (0). */
  selection(id: string, surfaceIds: number[], points: ClickPoint[]): Promise<MaskResult> {
    return fetch(`/api/images/${id}/selection`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ surface_ids: surfaceIds, points }),
    }).then((r) => json<MaskResult>(r));
  },

  imageUrl: (id: string) => `/api/images/${id}/image.png`,
  layerUrl: (id: string, name: string) => `/api/images/${id}/layers/${name}.png`,
};

/** Turn a white-on-black mask PNG into a tinted, semi-transparent overlay (data URL). */
export async function tintMask(maskPngB64: string, rgba: [number, number, number, number]): Promise<string> {
  const img = new Image();
  img.src = `data:image/png;base64,${maskPngB64}`;
  await img.decode();
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(img, 0, 0);
  const data = ctx.getImageData(0, 0, c.width, c.height);
  const px = data.data;
  for (let i = 0; i < px.length; i += 4) {
    const on = px[i] > 127;
    px[i] = rgba[0];
    px[i + 1] = rgba[1];
    px[i + 2] = rgba[2];
    px[i + 3] = on ? rgba[3] : 0;
  }
  ctx.putImageData(data, 0, 0);
  return c.toDataURL("image/png");
}

export interface SurfaceInfo {
  id: number;
  kind: "flat" | "curved";
  area_frac: number;
  normal: [number, number, number];
  centroid: [number, number]; // full-image pixels
  bbox: [number, number, number, number];
  depth: number;
  flatness: number;
}

export interface Surfaces {
  available: boolean;
  note: string | null;
  width: number; // label map size
  height: number;
  labels_png: string | null; // pixel value = surface id
  surfaces: SurfaceInfo[];
}

export interface UvGrid {
  width: number;
  height: number;
  data: string; // base64 little-endian float32 (u, v) pairs, row-major
}

export type SurfaceShape = "auto" | "flat" | "curved";

export interface Anchor {
  kind: "plane" | "curved";
  quad: [number, number][];
  size: [number, number];
  homography: number[]; // row-major, surface (u, v) -> image (x, y)
  normal: [number, number, number];
  fit_score: number;
  depth_check: { angle_deg: number; inlier_ratio: number } | null;
  appearance: { surface_albedo: number; illuminant: [number, number, number] };
  notes: string[];
  visible_png: string; // where ink may appear
  uv_grid?: UvGrid | null; // curved surfaces: (u, v) for every pixel, on a coarse grid
}

export function createAnchor(
  id: string,
  maskPngB64: string,
  quad?: [number, number][],
  seed?: [number, number],
  shape: SurfaceShape = "auto",
): Promise<Anchor> {
  return fetch(`/api/images/${id}/anchors`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    // seed: a point on the wanted face, so the server keeps that face only.
    body: JSON.stringify({ mask_png: maskPngB64, quad: quad ?? null, seed: seed ?? null, shape }),
  }).then((r) => json<Anchor>(r));
}
