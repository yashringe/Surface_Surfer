import { useCallback, useEffect, useRef, useState } from "react";
import { api, createAnchor, tintMask, type Anchor, type Analysis, type ClickPoint, type ImageMeta, type MaskResult } from "./api";
import { Compositor, type CompositorHandle, type TextLayer } from "./Compositor";
import { apply3, invert3, rectToQuad } from "./geometry";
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

type Phase = "idle" | "uploading" | "analysing" | "ready" | "error";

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
  const compositor = useRef<CompositorHandle>(null);

  const startWriting = async () => {
    if (!image || !mask) return;
    setBusy(true);
    setError(null);
    try {
      const first = clicks.find((c) => c.label === 1);
      const a = await createAnchor(image.id, mask.mask_png, undefined, first ? [first.x, first.y] : undefined);
      const [p, m] = await Promise.all([loadImage(api.imageUrl(image.id)), loadImage(`data:image/png;base64,${a.visible_png}`)]);
      setPhotoEl(p);
      setMaskEl(m);
      setAnchor(a);
      setLayer(
        (l) =>
          l ?? {
            text: "SAM",
            center: [a.size[0] / 2, a.size[1] / 2],
            capHeight: 0.35 * a.size[1],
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
  const dragTarget = useRef<"text" | number>("text");
  const onWriteDrag = async (x: number, y: number, phase: "down" | "move" | "up") => {
    if (!anchor || !image) return;
    if (phase === "down") {
      const reach = 0.03 * Math.max(image.width, image.height);
      const near = anchor.quad.findIndex(([qx, qy]) => Math.hypot(qx - x, qy - y) < reach);
      dragTarget.current = near >= 0 ? near : "text";
    }
    const target = dragTarget.current;
    if (target === "text") {
      const [u, v] = apply3(invert3(anchor.homography), x, y);
      setLayer((l) => (l ? { ...l, center: [u, v] } : l));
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
    try {
      setPhase("uploading");
      const meta = await api.upload(file);
      setImage(meta);
      setPhase("analysing");
      setAnalysis(await api.analyze(meta.id));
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
        <span className="sub">Milestone 2: select a surface and write on it</span>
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
              onClick={phase === "ready" && !anchor ? (p) => runSegment([...clicks, p]) : undefined}
              onDrag={anchor ? onWriteDrag : undefined}
              outline={anchor?.quad ?? null}
              handles={!!anchor}
            >
              {anchor && photoEl && maskEl && layer && (
                <Compositor ref={compositor} photo={photoEl} mask={maskEl} anchor={anchor} layers={[layer]} />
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
                <p className="hint">Click the surface to include it. Right click or Shift+click to exclude.</p>
                <div className="row">
                  <button onClick={() => autoSelect("wall")} disabled={busy}>Find wall</button>
                  <button onClick={() => runSegment(clicks.slice(0, -1))} disabled={busy || clicks.length === 0}>Undo click</button>
                  <button onClick={() => runSegment([])} disabled={busy || (clicks.length === 0 && !mask)}>Clear</button>
                </div>
                {mask && (
                  <p className="stat">
                    {mask.area_px.toLocaleString()} px · score {mask.score.toFixed(2)} · {mask.source}
                  </p>
                )}
                {mask && !anchor && (
                  <button className="primary" onClick={startWriting} disabled={busy}>
                    Write on this surface
                  </button>
                )}
              </Panel>

              {anchor && layer && (
                <Panel title="Write">
                  <p className="hint">
                    Drag the text to move it; it stays on the surface. Drag a white corner to fix the surface outline.
                  </p>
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
                    <li>surface fit {anchor.fit_score.toFixed(2)} (1 = clean four-sided outline)</li>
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
    ready: "Ready. Click a surface in the photo.",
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
