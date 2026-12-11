import { useCallback, useEffect, useRef, useState } from "react";
import { api, createAnchor, tintMask, type Anchor, type Analysis, type ClickPoint, type ImageMeta, type MaskResult, type SurfaceShape, type Surfaces } from "./api";
import { Compositor, type CompositorHandle, type Stroke, type TextLayer } from "./Compositor";
import { apply3, invert3, rectToQuad } from "./geometry";
import { decodeLabels, decodeUv, drawSurfaces, labelAt, uvAt, type LabelMap, type UvField } from "./surfaces";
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
  // Writing.
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const [photoEl, setPhotoEl] = useState<HTMLImageElement | null>(null);
  const [maskEl, setMaskEl] = useState<HTMLImageElement | null>(null);
  const [layer, setLayer] = useState<TextLayer | null>(null);
  const [strokes, setStrokes] = useState<Stroke[]>([]);
  const [tool, setTool] = useState<"text" | "draw">("text");
  const [brush, setBrush] = useState({ colour: "#f5f5f2", width: 0.02, opacity: 0.95 }); // width: share of surface height
  const [uvField, setUvField] = useState<UvField | null>(null);
  const compositor = useRef<CompositorHandle>(null);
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
      const [p, m] = await Promise.all([loadImage(api.imageUrl(image.id)), loadImage(`data:image/png;base64,${a.visible_png}`)]);
      setPhotoEl(p);
      setMaskEl(m);
      setUvField(a.uv_grid ? decodeUv(a.uv_grid) : null);
      setStrokes([]);
      setAnchor(a);
      setLayer(
        (l) =>
          l ?? {
            text: "SAM",
            center: [a.size[0] / 2, a.size[1] / 2],
            capHeight: Math.min(0.3 * a.size[1], 0.12 * a.size[0]),
            colour: "#f5f5f2",
            opacity: 0.96,
            fontFamily: FONT_FAMILY,
            fontWeight: 700,
          },
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  // Dragging in write mode: near a corner it reshapes the surface, elsewhere it moves the text.
  const dragTarget = useRef<"text" | "draw" | number>("text");
  const toSurface = (x: number, y: number): [number, number] =>
    uvField && image ? uvAt(uvField, image.width, image.height, x, y) : apply3(invert3(anchor!.homography), x, y);
  const onWriteDrag = async (x: number, y: number, phase: "down" | "move" | "up") => {
    if (!anchor || !image) return;
    if (phase === "down") {
      const reach = 0.03 * Math.max(image.width, image.height);
      const near = anchor.kind === "plane" ? anchor.quad.findIndex(([qx, qy]) => Math.hypot(qx - x, qy - y) < reach) : -1;
      dragTarget.current = near >= 0 ? near : tool;
    }
    const target = dragTarget.current;
    if (target === "text") {
      const [u, v] = toSurface(x, y);
      setLayer((l) => (l ? { ...l, center: [u, v] } : l));
      return;
    }
    if (target === "draw") {
      const p = toSurface(x, y);
      if (phase === "down") {
        setStrokes((ss) => [...ss, { points: [p], colour: brush.colour, opacity: brush.opacity, width: brush.width * anchor.size[1] }]);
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
      setAnchor({ ...anchor, quad, homography: rectToQuad(anchor.size[0], anchor.size[1], quad) });
    } catch {
      return; // corners crossed: ignore this position
    }
    if (phase === "up" && mask) {
      try {
        const a = await createAnchor(image.id, mask.mask_png, quad);
        setMaskEl(await loadImage(`data:image/png;base64,${a.visible_png}`));
        setLayer((l) => (l ? { ...l, capHeight: (l.capHeight / anchor.size[1]) * a.size[1], center: [(l.center[0] / anchor.size[0]) * a.size[0], (l.center[1] / anchor.size[1]) * a.size[1]] } : l));
        setAnchor(a);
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
    setAnchor(null);
    setLayer(null);
    setStrokes([]);
    setSurfaces(null);
    setLabels(null);
    setChosen([]);
    try {
      setPhase("uploading");
      const meta = await api.upload(file);
      setImage(meta);
      setPhase("analysing");
      setAnalysis(await api.analyze(meta.id));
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
    setAnchor(null);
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
    setAnchor(null);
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
                phase === "ready" && !anchor
                  ? (p) =>
                      useSurfaces
                        ? onSurfaceClick(shiftDown.current ? { ...p, label: 1 } : p, shiftDown.current)
                        : runSegment([...clicks, p])
                  : undefined
              }
              onDrag={anchor ? onWriteDrag : undefined}
              onHover={
                useSurfaces && !anchor && image
                  ? (p) => setHover(p ? labelAt(labels!, image.width, image.height, p.x, p.y) : 0)
                  : undefined
              }
              outline={anchor?.kind === "plane" ? anchor.quad : null}
              handles={anchor?.kind === "plane"}
            >
              {useSurfaces && !anchor && <canvas ref={surfaceCanvas} className="surfaces" />}
              {anchor && photoEl && maskEl && layer && (
                <Compositor ref={compositor} photo={photoEl} mask={maskEl} anchor={anchor} layers={[layer]} strokes={strokes} uv={uvField} />
              )}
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
                      : "Draw on the photo with the mouse or a pen; strokes follow the surface."}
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
                      <div className="row">
                        <button onClick={() => setStrokes((ss) => ss.slice(0, -1))} disabled={strokes.length === 0}>Undo stroke</button>
                        <button onClick={() => setStrokes([])} disabled={strokes.length === 0}>Clear drawing</button>
                      </div>
                    </>
                  )}
                  <input
                    className="text"
                    value={layer.text}
                    onChange={(e) => setLayer({ ...layer, text: e.target.value })}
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
                      onChange={(e) => setLayer({ ...layer, capHeight: +e.target.value * anchor.size[1] })}
                    />
                  </label>
                  <label className="slider">
                    paint
                    <input type="color" value={layer.colour} onChange={(e) => setLayer({ ...layer, colour: e.target.value })} />
                    opacity
                    <input type="range" min={0.1} max={1} step={0.02} value={layer.opacity} onChange={(e) => setLayer({ ...layer, opacity: +e.target.value })} />
                  </label>
                  <div className="row">
                    <button className="primary" onClick={exportPng}>Export PNG</button>
                    <button onClick={() => setAnchor(null)}>Back to selection</button>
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
