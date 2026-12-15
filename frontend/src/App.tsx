import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, createAnchor, tintMask, type Anchor, type Analysis, type ClickPoint, type ImageMeta, type MaskResult, type SurfaceShape, type Surfaces } from "./api";
import { Compositor, MAX_LIGHTS, WRAP_SHIFT, type CompositorHandle, type SceneLight, type SceneMaps, type Stroke, type SurfaceEdit, type TextLayer } from "./Compositor";
import { apply3, invert3, rectToQuad } from "./geometry";
import { decodeLabels, decodeUv, drawSurfaces, foldUv, labelAt, uvAt, type LabelMap, type UvField } from "./surfaces";
import { Viewer } from "./Viewer";

const FONT_FAMILY = '"Segoe UI", "Helvetica Neue", Arial, sans-serif';

function loadImage(src: string): Promise<HTMLImageElement> {
  const img = new Image();
  img.src = src;
  return img.decode().then(() => img);
}

const OVERLAYS = ["none", "depth", "normals", "confidence", "albedo", "shading", "lines"] as const;
type Overlay = (typeof OVERLAYS)[number];
const MASK_TINT: [number, number, number, number] = [40, 140, 255, 110];

type Phase = "idle" | "uploading" | "analysing" | "finding" | "ready" | "error";

/** The surface being written on now. `selection` is kept so dragging a corner can refit it. */
interface ActiveEdit extends SurfaceEdit {
  selection: MaskResult;
}

/** What Undo and Redo step through: the finished surfaces and the one being written on. */
interface Doc {
  done: SurfaceEdit[];
  active: ActiveEdit | null;
  lights: SceneLight[];
}

const EMPTY_DOC: Doc = { done: [], active: null, lights: [] };

/** The scene maps for one photo, plus a CPU copy of the depth to place lights in 3D. */
type Scene = SceneMaps & {
  depthAt: (x: number, y: number) => number | null;
  reliefAt: (x: number, y: number) => number; // 0..1, 0.5 = average height
};

async function loadScene(id: string, a: Analysis): Promise<Scene | null> {
  if (!a.geometry.metric || !a.geometry.depth16_range_m || !a.layers.includes("depth16")) return null;
  const [relief, normals, depth, shading] = await Promise.all(
    ["relief", "normals", "depth16", "shading"].map((n) => loadImage(api.layerUrl(id, n))),
  );
  const c = document.createElement("canvas");
  c.width = depth.naturalWidth;
  c.height = depth.naturalHeight;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(depth, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data;
  // The relief, smoothed a little: it moves the writing over the folds, and its finest grain
  // (the weave, noise) would otherwise tear the letters apart.
  g.drawImage(relief, 0, 0, c.width, c.height);
  const relImg = g.getImageData(0, 0, c.width, c.height);
  smoothRed(relImg, Math.max(1, Math.round(0.002 * Math.max(c.width, c.height))));
  const rel = relImg.data;
  const smooth = document.createElement("canvas");
  smooth.width = c.width;
  smooth.height = c.height;
  smooth.getContext("2d")!.putImageData(relImg, 0, 0);
  const [lo, hi] = a.geometry.depth16_range_m;
  const W = a.image.width, H = a.image.height;
  const at = (x: number, y: number) =>
    Math.min(c.height - 1, Math.max(0, Math.floor((y / H) * c.height))) * c.width + Math.min(c.width - 1, Math.max(0, Math.floor((x / W) * c.width)));
  const depthAt = (x: number, y: number) => {
    const i = at(x, y);
    if (px[4 * i + 2] < 128) return null;
    return lo + ((px[4 * i] * 256 + px[4 * i + 1]) / 65535) * (hi - lo);
  };
  const reliefAt = (x: number, y: number) => rel[4 * at(x, y)] / 255;
  return { relief: smooth, normals, depth, shading, K: a.camera.intrinsics, depthRange: [lo, hi], depthAt, reliefAt };
}

/** Three box blurs (about a Gaussian) of the red channel, copied to green and blue. */
function smoothRed(img: ImageData, r: number) {
  const { width: w, height: h, data } = img;
  let a = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = data[4 * i];
  const b = new Float32Array(w * h);
  const n = 2 * r + 1;
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += a[y * w + Math.min(w - 1, Math.max(0, i))];
      for (let x = 0; x < w; x++) {
        b[y * w + x] = s / n;
        s += a[y * w + Math.min(w - 1, x + r + 1)] - a[y * w + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += b[Math.min(h - 1, Math.max(0, i)) * w + x];
      for (let y = 0; y < h; y++) {
        a[y * w + x] = s / n;
        s += b[Math.min(h - 1, y + r + 1) * w + x] - b[Math.max(0, y - r) * w + x];
      }
    }
  }
  for (let i = 0; i < w * h; i++) data[4 * i] = data[4 * i + 1] = data[4 * i + 2] = a[i];
}
let nextEditId = 1;

/** The stroke whose ink is nearest (u, v), if it is within `reach` of the ink's edge; else -1. */
function strokeAt(strokes: Stroke[], [u, v]: [number, number], reach: number): number {
  let best = -1, bestD = Infinity;
  strokes.forEach((st, i) => {
    const p = st.points;
    for (let k = 0; k < p.length; k++) {
      const [ax, ay] = p[k];
      const [bx, by] = p[Math.min(k + 1, p.length - 1)];
      const dx = bx - ax, dy = by - ay;
      const t = dx || dy ? Math.max(0, Math.min(1, ((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy))) : 0;
      const d = Math.hypot(u - (ax + t * dx), v - (ay + t * dy)) - st.width / 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
  });
  return bestD <= reach ? best : -1;
}

/** The stroke `start` and every stroke whose ink touches it, directly or through others: one
 * drawing, however many pen strokes it took. */
function joinedStrokes(strokes: Stroke[], start: number): number[] {
  const touch = (a: Stroke, b: Stroke) => {
    const r = (a.width + b.width) / 2;
    for (const [ax, ay] of a.points) for (const [bx, by] of b.points) if (Math.hypot(ax - bx, ay - by) <= r) return true;
    return false;
  };
  const seen = new Set([start]);
  const queue = [start];
  while (queue.length) {
    const i = queue.pop()!;
    strokes.forEach((st, j) => {
      if (!seen.has(j) && touch(strokes[i], st)) {
        seen.add(j);
        queue.push(j);
      }
    });
  }
  return [...seen];
}

/** Whether a surface has anything on it worth keeping. */
const hasInk = (e: SurfaceEdit) => e.strokes.length > 0 || e.layers.some((l) => l.text.trim() !== "");

export function App() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [image, setImage] = useState<ImageMeta | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [models, setModels] = useState<Record<string, string>>({});
  const [overlay, setOverlay] = useState<Overlay>("none");
  const [opacity, setOpacity] = useState(0.7);
  const [clicks, setClicks] = useState<ClickPoint[]>([]);
  const [mask, setMask] = useState<MaskResult | null>(null);
  const [maskUrl, setMaskUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const requestSeq = useRef(0);
  // Writing: every finished surface keeps its writing; Undo and Redo step through `doc`.
  const [doc, setDoc] = useState<Doc>(EMPTY_DOC);
  const docRef = useRef<Doc>(EMPTY_DOC);
  const past = useRef<Doc[]>([]);
  const future = useRef<Doc[]>([]);
  const lastStep = useRef<{ kind: string; at: number }>({ kind: "", at: 0 });
  const [, setHistoryTick] = useState(0); // re-render when the Undo and Redo buttons change state
  const [photoEl, setPhotoEl] = useState<HTMLImageElement | null>(null);
  const [tool, setTool] = useState<"text" | "draw">("text");
  // width: share of surface height. drape: on a curved surface, draw as if on the cloth laid flat
  // and let the folds carry the line, the way the text rides over them.
  const [brush, setBrush] = useState({ colour: "#f5f5f2", width: 0.02, opacity: 0.95, drape: true });
  const compositor = useRef<CompositorHandle>(null);
  const [scene, setScene] = useState<Scene | null>(null);
  const [placing, setPlacing] = useState(false); // next click on the photo adds a light
  const [lightSel, setLightSel] = useState(0); // id of the light whose sliders show
  const active = doc.active;
  const anchor: Anchor | null = active?.anchor ?? null;
  const layer: TextLayer | null = active?.layers[0] ?? null;
  const strokes: Stroke[] = active?.strokes ?? [];
  const uvField: UvField | null = active?.uv ? foldUv(active.uv, 2 * active.wrap) : null;
  const edits = useMemo(() => (doc.active ? [...doc.done, doc.active] : doc.done), [doc]);

  /** Change the document. With `step`, the change can be undone: the state before it is saved,
   *  except that repeats of the same kind of step within a second (typing, dragging a slider)
   *  are undone together, like in Paint. Without `step` it is a live update inside a step. */
  const change = (next: Doc | ((d: Doc) => Doc), step?: string) => {
    const before = docRef.current;
    const after = typeof next === "function" ? next(before) : next;
    if (after === before) return;
    if (step) {
      const now = Date.now();
      const merge = step === lastStep.current.kind && now - lastStep.current.at < 1000 && !step.startsWith("!");
      if (!merge) {
        past.current = [...past.current.slice(-99), before];
        future.current = [];
      }
      lastStep.current = { kind: step, at: now };
      setHistoryTick((n) => n + 1);
    }
    docRef.current = after;
    setDoc(after);
  };
  const changeActive = (f: (a: ActiveEdit) => ActiveEdit, step?: string) =>
    change((d) => (d.active ? { ...d, active: f(d.active) } : d), step);
  const setLayer = (f: (l: TextLayer) => TextLayer, step?: string) =>
    changeActive((a) => ({ ...a, layers: [f(a.layers[0])] }), step);
  const setStrokes = (f: (s: Stroke[]) => Stroke[], step?: string) => changeActive((a) => ({ ...a, strokes: f(a.strokes) }), step);
  const undo = () => {
    const prev = past.current.pop();
    if (!prev) return;
    future.current.push(docRef.current);
    lastStep.current = { kind: "", at: 0 };
    docRef.current = prev;
    setDoc(prev);
    setHistoryTick((n) => n + 1);
  };
  const redo = () => {
    const next = future.current.pop();
    if (!next) return;
    past.current.push(docRef.current);
    lastStep.current = { kind: "", at: 0 };
    docRef.current = next;
    setDoc(next);
    setHistoryTick((n) => n + 1);
  };
  const resetDoc = () => {
    past.current = [];
    future.current = [];
    docRef.current = EMPTY_DOC;
    setDoc(EMPTY_DOC);
  };
  // Lights: a click on the photo places one, floating in front of the surface there.
  const lightPos = (x: number, y: number, lift: number): [number, number, number] | null => {
    const d = scene?.depthAt(x, y);
    if (!scene || d == null) return null;
    const K = scene.K;
    const P = [((x - K[0][2]) / K[0][0]) * d, ((y - K[1][2]) / K[1][1]) * d, d];
    return [P[0] * (1 - lift), P[1] * (1 - lift), P[2] * (1 - lift)];
  };
  const addLightAt = (p: ClickPoint) => {
    setPlacing(false);
    const lift = 0.25;
    const pos = lightPos(p.x, p.y, lift);
    if (!pos) {
      setError("There is no depth there to light. Pick a point on a surface.");
      return;
    }
    const d = pos[2] / (1 - lift);
    const id = nextEditId++;
    change((doc) => ({
      ...doc,
      lights: [...doc.lights, { id, x: p.x, y: p.y, pos, lift, colour: "#ffe2b0", intensity: 1.2, reach: 0.3 * d, shine: 0.1 }],
    }), "!light");
    setLightSel(id);
  };
  const changeLight = (id: number, f: (l: SceneLight) => SceneLight, step: string) =>
    change((doc) => ({
      ...doc,
      lights: doc.lights.map((l) => {
        if (l.id !== id) return l;
        const n = f(l);
        return { ...n, pos: lightPos(n.x, n.y, n.lift) ?? n.pos };
      }),
    }), step);
  const selLight = doc.lights.find((l) => l.id === lightSel) ?? doc.lights.at(-1) ?? null;

  /** Finish the surface being written on: its writing stays, and you pick the next surface. */
  const finishSurface = () =>
    change((d) => {
      if (!d.active) return d;
      const { selection: _s, ...kept } = d.active;
      return { ...d, done: hasInk(kept) ? [...d.done, kept] : d.done, active: null };
    }, "!finish");
  // Ctrl+Z undoes, Ctrl+Y or Ctrl+Shift+Z redoes (the text box keeps its own undo while typing).
  const undoRef = useRef({ undo, redo });
  undoRef.current = { undo, redo };
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "TEXTAREA" || (el.tagName === "INPUT" && (el as HTMLInputElement).type === "text"))) return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) undoRef.current.undo();
      else if (k === "y" || (k === "z" && e.shiftKey)) undoRef.current.redo();
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
  // Surfaces found by the depth model; a selection is a set of them plus add/cut-out clicks.
  const [surfaces, setSurfaces] = useState<Surfaces | null>(null);
  const [labels, setLabels] = useState<LabelMap | null>(null);
  const [chosen, setChosen] = useState<number[]>([]);
  const [hover, setHover] = useState(0);
  const [shape, setShape] = useState<SurfaceShape>("auto");
  const surfaceCanvas = useRef<HTMLCanvasElement>(null);
  const shiftDown = useRef(false);
  useEffect(() => {
    const on = (e: KeyboardEvent) => (shiftDown.current = e.shiftKey);
    window.addEventListener("keydown", on);
    window.addEventListener("keyup", on);
    return () => {
      window.removeEventListener("keydown", on);
      window.removeEventListener("keyup", on);
    };
  }, []);
  const useSurfaces = !!(surfaces?.available && labels);

  const startWriting = async () => {
    if (!image || !mask) return;
    setBusy(true);
    setError(null);
    try {
      const first = clicks.find((c) => c.label === 1);
      const firstSurface = surfaces?.surfaces.find((sf) => sf.id === chosen[0]);
      const seed: [number, number] | undefined = first ? [first.x, first.y] : firstSurface?.centroid;
      // Several surfaces chosen together (a building's corner, the facets of a fold): treat
      // them as one curved surface so the writing runs across all of them.
      const effective: SurfaceShape = shape === "auto" && useSurfaces && chosen.length > 1 ? "curved" : shape;
      const a = await createAnchor(image.id, mask.mask_png, undefined, seed, effective);
      const [p, m] = await Promise.all([photoEl ?? loadImage(api.imageUrl(image.id)), loadImage(`data:image/png;base64,${a.visible_png}`)]);
      setPhotoEl(p);
      // A new surface starts empty, in the style last used, centred and sized to fit it.
      const prev = docRef.current.done.at(-1)?.layers[0];
      const text: TextLayer = {
        text: "", // start empty: the box is focused and waiting for your own words
        center: [a.size[0] / 2, a.size[1] / 2],
        capHeight: Math.min(0.3 * a.size[1], 0.12 * a.size[0]),
        colour: prev?.colour ?? "#f5f5f2",
        opacity: prev?.opacity ?? 0.96,
        fontFamily: prev?.fontFamily ?? FONT_FAMILY,
        fontWeight: prev?.fontWeight ?? 700,
      };
      change(
        (d) => ({
          ...d,
          active: {
            id: nextEditId++, mask: m, anchor: a, layers: [text], strokes: [], uv: a.uv_grid ? decodeUv(a.uv_grid) : null, selection: mask,
            wrap: a.kind === "curved" ? 0.5 : 0, // curved surfaces follow their folds from the start
          },
        }),
        "!start",
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  // Dragging in write mode: near a corner it reshapes the surface, elsewhere it moves the text.
  const dragTarget = useRef<"text" | "draw" | "move" | "none" | number>("text");
  // A drawing being moved with the right button: which strokes, where the drag began (on the
  // cloth laid flat) and the strokes as they were, so every move offsets from the start.
  const moving = useRef<{ group: number[]; start: [number, number]; orig: Stroke[]; moved: boolean } | null>(null);
  // Where the pointer is on the surface, in the same coordinates the compositor uses: folds
  // scaled, and read from a point shifted by the relief, so ink lands right under the pointer.
  const toSurface = (x0: number, y0: number): [number, number] => {
    const shift = scene && image && active?.uv ? active.wrap * WRAP_SHIFT * Math.max(image.width, image.height) * (scene.reliefAt(x0, y0) - 0.5) : 0;
    const x = x0, y = y0 + shift;
    return uvField && image ? uvAt(uvField, image.width, image.height, x, y) : apply3(invert3(anchor!.homography), x, y);
  };
  // Where the pointer is on the cloth with its folds ironed out. A line drawn there is then
  // draped: the folds bend it, hide it behind ridges and shade it, exactly as they do the text.
  const toFlatSurface = (x: number, y: number): [number, number] =>
    active?.uv && image ? uvAt(foldUv(active.uv, 0), image.width, image.height, x, y) : toSurface(x, y);
  const onWriteDrag = async (x: number, y: number, phase: "down" | "move" | "up", button = 0) => {
    if (!anchor || !image) return;
    if (phase === "down" && button === 2) {
      // Right button on a drawing: pick it up, with every stroke joined to it.
      const hit = strokeAt(strokes, toSurface(x, y), 0.012 * anchor.size[1]);
      if (hit < 0) {
        dragTarget.current = "none";
        return;
      }
      moving.current = { group: joinedStrokes(strokes, hit), start: toFlatSurface(x, y), orig: strokes, moved: false };
      dragTarget.current = "move";
      return;
    }
    if (phase === "down") {
      const reach = 0.03 * Math.max(image.width, image.height);
      const near = anchor.kind === "plane" ? anchor.quad.findIndex(([qx, qy]) => Math.hypot(qx - x, qy - y) < reach) : -1;
      dragTarget.current = near >= 0 ? near : tool;
    }
    const target = dragTarget.current;
    if (target === "none") return;
    if (target === "move") {
      const m = moving.current;
      if (!m) return;
      if (phase === "up") {
        moving.current = null;
        return;
      }
      // Offset on the cloth laid flat, so the drawing glides over the folds instead of jumping
      // between them; it is drawn afresh where it lands, with that spot's folds, light and weave.
      const [u, v] = toFlatSurface(x, y);
      const du = u - m.start[0], dv = v - m.start[1];
      const inGroup = new Set(m.group);
      const step = m.moved ? undefined : "!move drawing";
      m.moved = true;
      setStrokes(() => m.orig.map((st, i) => (inGroup.has(i) ? { ...st, points: st.points.map(([a, b]) => [a + du, b + dv] as [number, number]) } : st)), step);
      return;
    }
    if (target === "text") {
      const [u, v] = toSurface(x, y);
      setLayer((l) => ({ ...l, center: [u, v] }), phase === "down" ? "!move text" : undefined);
      return;
    }
    if (target === "draw") {
      const p = brush.drape ? toFlatSurface(x, y) : toSurface(x, y);
      if (phase === "down") {
        setStrokes((ss) => [...ss, { points: [p], colour: brush.colour, opacity: brush.opacity, width: brush.width * anchor.size[1] }], "!stroke");
      } else if (phase === "move") {
        setStrokes((ss) => {
          if (ss.length === 0) return ss;
          const last = ss[ss.length - 1];
          const [pu, pv] = last.points[last.points.length - 1];
          // Skip points closer than a fifth of the brush: keeps strokes light while drawing.
          if (Math.hypot(p[0] - pu, p[1] - pv) < last.width / 5) return ss;
          return [...ss.slice(0, -1), { ...last, points: [...last.points, p] }];
        });
      }
      return;
    }
    const quad = anchor.quad.map((q, i) => (i === target ? [x, y] : q)) as [number, number][];
    try {
      // Live preview with the current proportions; the server refines them on release.
      const homography = rectToQuad(anchor.size[0], anchor.size[1], quad);
      changeActive((ae) => ({ ...ae, anchor: { ...ae.anchor, quad, homography } }), phase === "down" ? "!corner" : undefined);
    } catch {
      return; // corners crossed: ignore this position
    }
    if (phase === "up" && active) {
      try {
        const a = await createAnchor(image.id, active.selection.mask_png, quad);
        const m = await loadImage(`data:image/png;base64,${a.visible_png}`);
        const old = anchor.size;
        // Keep the text and drawing where they were, in proportion to the refitted surface.
        const sx = a.size[0] / old[0], sy = a.size[1] / old[1];
        changeActive((ae) => ({
          ...ae,
          mask: m,
          anchor: a,
          layers: ae.layers.map((l) => ({ ...l, capHeight: l.capHeight * sy, center: [l.center[0] * sx, l.center[1] * sy] })),
          strokes: ae.strokes.map((s) => ({ ...s, width: s.width * sy, points: s.points.map(([pu, pv]) => [pu * sx, pv * sy] as [number, number]) })),
        }));
      } catch (e) {
        setError(String(e));
      }
    }
  };

  const exportPng = async () => {
    const blob = await compositor.current?.exportPng();
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `surfacetype-${image?.id ?? "export"}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const refreshHealth = () => api.health().then((h) => setModels(h.models)).catch(() => undefined);
  useEffect(() => {
    refreshHealth();
  }, []);

  const onFile = useCallback(async (file: File) => {
    setError(null);
    setAnalysis(null);
    setClicks([]);
    setMask(null);
    setMaskUrl(null);
    setOverlay("none");
    resetDoc();
    setPhotoEl(null);
    setScene(null);
    setPlacing(false);
    setSurfaces(null);
    setLabels(null);
    setChosen([]);
    try {
      setPhase("uploading");
      const meta = await api.upload(file);
      setImage(meta);
      loadImage(api.imageUrl(meta.id)).then(setPhotoEl, () => undefined);
      setPhase("analysing");
      const an = await api.analyze(meta.id);
      setAnalysis(an);
      loadScene(meta.id, an).then(setScene, () => setScene(null));
      setPhase("finding");
      const sf = await api.surfaces(meta.id);
      setSurfaces(sf);
      setLabels(sf.available && sf.labels_png ? await decodeLabels(sf.labels_png) : null);
      setPhase("ready");
      refreshHealth();
    } catch (e) {
      setError(String(e));
      setPhase("error");
    }
  }, []);

  const showMask = async (m: MaskResult | null) => {
    setMask(m);
    setMaskUrl(m && m.area_px > 0 ? await tintMask(m.mask_png, MASK_TINT) : null);
  };

  const runSegment = async (next: ClickPoint[]) => {
    if (!image) return;
    if (docRef.current.active) finishSurface();
    setClicks(next);
    if (next.length === 0) return showMask(null);
    const seq = ++requestSeq.current;
    setBusy(true);
    try {
      const m = await api.segment(image.id, next);
      if (seq === requestSeq.current) await showMask(m); // drop stale answers
    } catch (e) {
      setError(String(e));
    } finally {
      if (seq === requestSeq.current) setBusy(false);
    }
  };

  // Surface mode: click picks a surface, Shift+click adds or removes one (or adds the area under
  // the click when it is on no surface), right click cuts out what is under it.
  const updateSelection = async (ids: number[], pts: ClickPoint[]) => {
    if (!image) return;
    if (docRef.current.active) finishSurface();
    setChosen(ids);
    setClicks(pts);
    if (ids.length === 0 && !pts.some((p) => p.label === 1)) return showMask(null);
    const seq = ++requestSeq.current;
    setBusy(true);
    try {
      const m = await api.selection(image.id, ids, pts);
      if (seq === requestSeq.current) await showMask(m);
    } catch (e) {
      setError(String(e));
    } finally {
      if (seq === requestSeq.current) setBusy(false);
    }
  };

  const onSurfaceClick = (p: ClickPoint, additive: boolean) => {
    if (!image || !labels) return;
    const id = labelAt(labels, image.width, image.height, p.x, p.y);
    if (p.label === 0) return updateSelection(chosen, [...clicks, p]);
    if (!additive) return id ? updateSelection([id], []) : updateSelection([], [p]);
    if (id && !chosen.includes(id)) return updateSelection([...chosen, id], clicks);
    if (id && chosen.includes(id)) return updateSelection(chosen.filter((c) => c !== id), clicks);
    return updateSelection(chosen, [...clicks, p]);
  };

  // Redraw the surface map when the selection or the hovered surface changes.
  useEffect(() => {
    if (surfaceCanvas.current && labels) drawSurfaces(surfaceCanvas.current, labels, new Set(chosen), hover);
  }, [labels, chosen, hover, anchor]);

  const hovered = surfaces?.surfaces.find((sf) => sf.id === hover);

  /** Select the wall (or ground) by name, picked from the surfaces by which way they face.
   *  Pressing again moves on to the next candidate, such as the building's other side. */
  const findSurface = async (concept: string) => {
    if (!image) return;
    setBusy(true);
    try {
      const ids = (await api.propose(image.id, concept)).flatMap((m) => m.surface_ids ?? []);
      if (ids.length === 0) {
        setError(`No surface here looks like ${concept === "ground" ? "the ground" : `a ${concept}`}. Click on it instead.`);
        return;
      }
      setError(null);
      const at = chosen.length === 1 ? ids.indexOf(chosen[0]) : -1;
      await updateSelection([ids[(at + 1) % ids.length]], []);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const autoSelect = async (concept: string) => {
    if (!image) return;
    setBusy(true);
    try {
      const found = await api.propose(image.id, concept);
      if (found.length === 0) {
        setError(`No automatic "${concept}" found with the ${analysis?.segmenter ?? "current"} segmenter. Click on it instead.`);
      } else {
        setError(null);
        setClicks([]);
        await showMask(found[0]);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="app">
      <header>
        <h1>SurfaceType</h1>
        <span className="sub">Pick a surface, write or draw on it</span>
        <span className="models" title={Object.entries(models).map(([k, v]) => `${k}: ${v}`).join("\n")}>
          geometry: {shortStatus(models.geometry)} · segmenter: {shortStatus(models.segmenter)}
        </span>
      </header>

      <main>
        <section className="stage">
          {image ? (
            <Viewer
              imageUrl={api.imageUrl(image.id)}
              width={image.width}
              height={image.height}
              overlayUrl={analysis && overlay !== "none" ? api.layerUrl(image.id, overlay) : null}
              overlayOpacity={opacity}
              maskUrl={anchor ? null : maskUrl}
              clicks={anchor ? [] : clicks}
              onClick={
                placing
                  ? addLightAt
                  : phase === "ready" && !anchor
                  ? (p) =>
                      useSurfaces
                        ? onSurfaceClick(shiftDown.current ? { ...p, label: 1 } : p, shiftDown.current)
                        : runSegment([...clicks, p])
                  : undefined
              }
              onDrag={anchor && !placing ? onWriteDrag : undefined}
              markers={doc.lights.map((l) => ({ x: l.x, y: l.y, selected: l.id === selLight?.id }))}
              onHover={
                useSurfaces && !anchor && image
                  ? (p) => setHover(p ? labelAt(labels!, image.width, image.height, p.x, p.y) : 0)
                  : undefined
              }
              base={
                photoEl && (edits.length > 0 || doc.lights.length > 0) ? (
                  <Compositor ref={compositor} photo={photoEl} edits={edits} scene={scene} lights={doc.lights} />
                ) : null
              }
              outline={anchor?.kind === "plane" ? anchor.quad : null}
              handles={anchor?.kind === "plane"}
            >
              {useSurfaces && !anchor && <canvas ref={surfaceCanvas} className="surfaces" />}
            </Viewer>
          ) : (
            <DropZone onFile={onFile} />
          )}
        </section>

        <aside>
          <Panel title="Photo">
            <label className="button">
              Upload photo
              <input type="file" accept="image/*" hidden onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
            </label>
            <p className="status">{statusText(phase, busy)}</p>
            {error && <p className="error">{error}</p>}
          </Panel>

          {image && (edits.length > 0 || doc.lights.length > 0 || past.current.length > 0 || future.current.length > 0) && (
            <Panel title="Your edits">
              <p className="stat">
                {doc.done.length === 0
                  ? "Writing on the first surface."
                  : `${doc.done.length} surface${doc.done.length === 1 ? "" : "s"} finished${active ? ", writing on one more" : ""}.`}
              </p>
              <div className="row">
                <button onClick={undo} disabled={past.current.length === 0} title="Undo the last step (Ctrl+Z)">Undo</button>
                <button onClick={redo} disabled={future.current.length === 0} title="Redo (Ctrl+Y)">Redo</button>
                <button className="primary" onClick={exportPng} disabled={edits.length === 0 && doc.lights.length === 0}>Export PNG</button>
              </div>
            </Panel>
          )}

          {analysis && (
            <>
              <Panel title="Select a surface">
                {useSurfaces ? (
                  <>
                    <p className="hint">
                      {surfaces!.surfaces.length} surfaces found, each outlined. Click one to select it. Shift+click to add
                      another surface (writing then runs across all of them, round a corner or over folds) or to remove one.
                      Right click to cut something out, such as a window or a sign.
                    </p>
                    <p className="stat">
                      {hovered
                        ? `Surface ${hovered.id}: ${hovered.kind}, ${describeFacing(hovered.normal)}, ${hovered.depth.toFixed(1)} m away`
                        : "Point at a surface to see what it is."}
                    </p>
                    <div className="row">
                      <button onClick={() => findSurface("wall")} disabled={busy} title="Press again for the next wall">Find wall</button>
                      <button onClick={() => findSurface("ground")} disabled={busy}>Find ground</button>
                    </div>
                    <div className="row">
                      <button onClick={() => updateSelection(chosen, clicks.slice(0, -1))} disabled={busy || clicks.length === 0}>Undo cut</button>
                      <button onClick={() => updateSelection([], [])} disabled={busy || (chosen.length === 0 && !mask)}>Clear</button>
                    </div>
                  </>
                ) : (
                  <>
                    <p className="hint">Click the surface to include it. Right click or Shift+click to exclude.</p>
                    {surfaces?.note && <p className="hint">{surfaces.note}.</p>}
                    <div className="row">
                      {/* Finding by name needs text prompts (SAM 3); without depth there are no surfaces to pick from. */}
                      {/sam\s*3/i.test(analysis?.segmenter ?? "") && (
                        <button onClick={() => autoSelect("wall")} disabled={busy}>Find wall</button>
                      )}
                      <button onClick={() => runSegment(clicks.slice(0, -1))} disabled={busy || clicks.length === 0}>Undo click</button>
                      <button onClick={() => runSegment([])} disabled={busy || (clicks.length === 0 && !mask)}>Clear</button>
                    </div>
                  </>
                )}
                {mask && (
                  <p className="stat">
                    {mask.area_px.toLocaleString()} px selected{useSurfaces ? ` from ${chosen.length} surface${chosen.length === 1 ? "" : "s"}` : ` · score ${mask.score.toFixed(2)} · ${mask.source}`}
                  </p>
                )}
                {mask && !anchor && (
                  <>
                    <label className="slider">
                      shape
                      <select value={shape} onChange={(e) => setShape(e.target.value as SurfaceShape)}>
                        <option value="auto">automatic</option>
                        <option value="flat">flat (wall, sign, floor)</option>
                        <option value="curved">curved (cloth, column, car)</option>
                      </select>
                    </label>
                    <button className="primary" onClick={startWriting} disabled={busy}>
                      Finalise surface and write
                    </button>
                  </>
                )}
              </Panel>

              {anchor && layer && (
                <Panel title="Write">
                  <div className="row">
                    <button className={tool === "text" ? "on" : ""} onClick={() => setTool("text")}>Text</button>
                    <button className={tool === "draw" ? "on" : ""} onClick={() => setTool("draw")}>Draw</button>
                  </div>
                  <p className="hint">
                    {tool === "text"
                      ? "Drag on the photo to move the text; it stays on the surface."
                      : "Draw on the photo with the mouse or a pen; strokes follow the surface. Right-click and drag a drawing to move it."}
                    {anchor.kind === "plane" ? " Drag a white corner to fix the surface outline." : " This surface is curved: writing follows its folds."}
                  </p>
                  {tool === "draw" && (
                    <>
                      <label className="slider">
                        brush
                        <input type="color" value={brush.colour} onChange={(e) => setBrush({ ...brush, colour: e.target.value })} />
                        width
                        <input type="range" min={0.003} max={0.1} step={0.001} value={brush.width} onChange={(e) => setBrush({ ...brush, width: +e.target.value })} />
                      </label>
                      {active?.uv && (
                        <label className="slider" title="On: draw as if on the cloth laid flat, and the folds bend your line like the text. Off: the ink lands exactly under the pointer.">
                          <input type="checkbox" checked={brush.drape} onChange={(e) => setBrush({ ...brush, drape: e.target.checked })} />
                          drape over folds
                        </label>
                      )}
                      <div className="row">
                        <button onClick={() => setStrokes(() => [], "!clear")} disabled={strokes.length === 0}>Clear drawing</button>
                      </div>
                    </>
                  )}
                  <input
                    className="text"
                    value={layer.text}
                    onChange={(e) => setLayer((l) => ({ ...l, text: e.target.value }), "type")}
                    placeholder="Type here"
                    autoFocus
                  />
                  <label className="slider">
                    size
                    <input
                      type="range"
                      min={0.03}
                      max={0.9}
                      step={0.01}
                      value={layer.capHeight / anchor.size[1]}
                      onChange={(e) => setLayer((l) => ({ ...l, capHeight: +e.target.value * anchor.size[1] }), "size")}
                    />
                  </label>
                  <label className="slider" title="Turn the text: left of the middle anticlockwise, right of it clockwise. Double-click to set it upright again.">
                    rotate
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={1}
                      value={layer.rotation ?? 0}
                      onChange={(e) => setLayer((l) => ({ ...l, rotation: +e.target.value }), "rotate")}
                      onDoubleClick={() => setLayer((l) => ({ ...l, rotation: 0 }), "!upright")}
                    />
                    <span className="value">{Math.round(layer.rotation ?? 0)}°</span>
                  </label>
                  {active?.uv && (
                    <label className="slider" title="How deep the folds and contours are for the writing: middle = as measured, left = ironed flat, right = deeper">
                      follow folds
                      <input type="range" min={0} max={1} step={0.02} value={active!.wrap} onChange={(e) => changeActive((a) => ({ ...a, wrap: +e.target.value }), "wrap")} />
                    </label>
                  )}
                  <label className="slider">
                    paint
                    <input type="color" value={layer.colour} onChange={(e) => setLayer((l) => ({ ...l, colour: e.target.value }), "colour")} />
                    opacity
                    <input type="range" min={0.1} max={1} step={0.02} value={layer.opacity} onChange={(e) => setLayer((l) => ({ ...l, opacity: +e.target.value }), "opacity")} />
                  </label>
                  <div className="row">
                    <button className="primary" onClick={finishSurface} title="This surface keeps its writing">
                      Done, write on another surface
                    </button>
                  </div>
                  <ul className="notes">
                    {anchor.kind === "plane" && <li>surface fit {anchor.fit_score.toFixed(2)} (1 = clean four-sided outline)</li>}
                    {anchor.depth_check && <li>depth model agrees within {anchor.depth_check.angle_deg}°</li>}
                    {anchor.notes.map((n) => (
                      <li key={n}>{n}</li>
                    ))}
                  </ul>
                </Panel>
              )}

              {scene && (
                <Panel title="Paint with light">
                  <p className="hint">
                    Add a light, then click where it should shine. It lights the scene from in front of that point, following every
                    fold and contour, and things in its way cast shadows (traced through the depth map).
                  </p>
                  <div className="row wrap">
                    <button className={placing ? "on" : ""} onClick={() => setPlacing((v) => !v)} disabled={doc.lights.length >= MAX_LIGHTS}>
                      {placing ? "Click the photo…" : "Add light"}
                    </button>
                    {doc.lights.map((l, i) => (
                      <button key={l.id} className={l.id === selLight?.id ? "on" : ""} onClick={() => setLightSel(l.id)}>
                        Light {i + 1}
                      </button>
                    ))}
                  </div>
                  {selLight && (
                    <>
                      <label className="slider">
                        colour
                        <input type="color" value={selLight.colour} onChange={(e) => changeLight(selLight.id, (l) => ({ ...l, colour: e.target.value }), "light colour")} />
                        brightness
                        <input type="range" min={0} max={8} step={0.1} value={selLight.intensity} onChange={(e) => changeLight(selLight.id, (l) => ({ ...l, intensity: +e.target.value }), "light brightness")} />
                      </label>
                      <label className="slider">
                        height
                        <input type="range" min={0.03} max={0.7} step={0.01} value={selLight.lift} onChange={(e) => changeLight(selLight.id, (l) => ({ ...l, lift: +e.target.value }), "light height")} />
                        reach
                        <input type="range" min={0.02} max={3} step={0.01} value={selLight.reach} onChange={(e) => changeLight(selLight.id, (l) => ({ ...l, reach: +e.target.value }), "light reach")} />
                      </label>
                      <label className="slider">
                        shine
                        <input type="range" min={0} max={1} step={0.02} value={selLight.shine} onChange={(e) => changeLight(selLight.id, (l) => ({ ...l, shine: +e.target.value }), "light shine")} />
                        <button onClick={() => change((d) => ({ ...d, lights: d.lights.filter((l) => l.id !== selLight.id) }), "!remove light")}>Remove</button>
                      </label>
                    </>
                  )}
                </Panel>
              )}

              <Panel title="Scene analysis">
                <div className="row wrap">
                  {OVERLAYS.map((o) => (
                    <button key={o} className={o === overlay ? "on" : ""} onClick={() => setOverlay(o)}>
                      {o}
                    </button>
                  ))}
                </div>
                <label className="slider">
                  overlay opacity
                  <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} />
                </label>
                <dl>
                  <dt>Geometry</dt>
                  <dd>
                    {analysis.geometry.source} {analysis.geometry.metric ? "(metric)" : "(not metric)"}, confidence{" "}
                    {analysis.geometry.mean_confidence.toFixed(2)}
                  </dd>
                  <dt>Camera</dt>
                  <dd>{analysis.camera.hfov_deg.toFixed(1)}° horizontal field of view</dd>
                  <dt>Lines</dt>
                  <dd>
                    {analysis.lines.segments} segments,{" "}
                    {analysis.lines.vanishing_points.map((v) => v.kind).join(", ") || "no"} vanishing points
                  </dd>
                  <dt>Shading split</dt>
                  <dd>{analysis.intrinsics.source}</dd>
                  <dt>Timings</dt>
                  <dd>
                    {Object.entries(analysis.timings_ms)
                      .map(([k, v]) => `${k.replace("_ms", "")} ${Math.round(v)} ms`)
                      .join(" · ")}
                  </dd>
                </dl>
                {analysis.geometry.notes.length > 0 && (
                  <ul className="notes">
                    {analysis.geometry.notes.map((n) => (
                      <li key={n}>{n}</li>
                    ))}
                  </ul>
                )}
              </Panel>
            </>
          )}
        </aside>
      </main>
    </div>
  );
}

/** "faces left", "faces you", "faces up" ... from a camera-space normal (x right, y down, z forward). */
function describeFacing(n: [number, number, number]): string {
  const [x, y, z] = n;
  if (-y > 0.7) return "faces up (a floor, a roof)";
  if (y > 0.7) return "faces down (a ceiling)";
  const yaw = (Math.atan2(x, -z) * 180) / Math.PI;
  if (Math.abs(yaw) < 20) return "faces you";
  return yaw < 0 ? `faces left (${Math.round(-yaw)}°)` : `faces right (${Math.round(yaw)}°)`;
}

/** "classic fallback (ModuleNotFoundError: ...)" -> "classic fallback"; full text is in the tooltip. */
function shortStatus(s: string | undefined): string {
  return s ? s.replace(/\s*\(.*\)$/, "") : "not loaded yet";
}

function statusText(phase: Phase, busy: boolean): string {
  if (busy) return "Selecting…";
  return {
    idle: "Upload any photo to start.",
    uploading: "Uploading…",
    analysing: "Analysing the scene (depth, normals, lighting, lines)…",
    finding: "Finding the surfaces…",
    ready: "Ready. Pick a surface in the photo.",
    error: "Something went wrong.",
  }[phase];
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="panel">
      <h2>{title}</h2>
      {children}
    </div>
  );
}

function DropZone({ onFile }: { onFile: (f: File) => void }) {
  const [over, setOver] = useState(false);
  return (
    <div
      className={over ? "drop over" : "drop"}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onFile(f);
      }}
    >
      Drop a photo here, or use Upload photo.
    </div>
  );
}
