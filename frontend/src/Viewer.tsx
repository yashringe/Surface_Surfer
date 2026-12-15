import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from "react";
import type { ClickPoint } from "./api";

interface Props {
  imageUrl: string;
  width: number;
  height: number;
  overlayUrl: string | null;
  overlayOpacity: number;
  maskUrl: string | null;
  clicks: ClickPoint[];
  onClick?: (p: ClickPoint) => void;
  /** Write mode: called on press and while dragging, in image pixels. Replaces onClick. */
  onDrag?: (x: number, y: number, phase: "down" | "move" | "up", button: number) => void; // button: 0 left, 2 right
  /** Pointer position over the photo in image pixels, or null when it leaves. */
  onHover?: (p: { x: number; y: number } | null) => void;
  outline?: [number, number][] | null;
  handles?: boolean; // draw draggable corner handles on the outline
  children?: ReactNode;
  /** Drawn right over the photo, under the overlays and the selection (the finished writing). */
  base?: ReactNode;
  /** Added lights, drawn as small suns; the selected one is ringed. */
  markers?: { x: number; y: number; selected: boolean }[];
}

/** Shows the photo with stacked overlays and turns clicks into full-resolution pixel
 * coordinates. Left click includes, right click or Shift+click excludes. */
export function Viewer({ imageUrl, width, height, overlayUrl, overlayOpacity, maskUrl, clicks, onClick, onDrag, onHover, outline, handles, children, base, markers = [] }: Props) {
  const dragging = useRef(false);
  const dragButton = useRef(0);
  // Fit the photo inside the stage without distorting it.
  const host = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const fit = () => {
      const s = Math.min(el.clientWidth / width, el.clientHeight / height);
      setBox({ w: Math.floor(width * s), h: Math.floor(height * s) });
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [width, height]);

  const xy = (e: MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * width, ((e.clientY - r.top) / r.height) * height] as const;
  };
  const toImage = (e: MouseEvent<HTMLDivElement>, label: 0 | 1) => {
    if (onDrag) return;
    const [x, y] = xy(e);
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    onClick?.({ x, y, label });
  };
  const drag = (e: PointerEvent<HTMLDivElement>, phase: "down" | "move" | "up") => {
    if (!onDrag) return;
    if (phase === "down") {
      dragging.current = true;
      dragButton.current = e.button;
      e.currentTarget.setPointerCapture(e.pointerId);
    }
    if (!dragging.current) return;
    onDrag(...xy(e), phase, dragButton.current);
    if (phase === "up") dragging.current = false;
  };

  return (
    <div className="viewer-host" ref={host}>
    <div
      className="viewer"
      style={{ width: box.w, height: box.h }}
      onClick={(e) => toImage(e, e.shiftKey ? 0 : 1)}
      onPointerDown={(e) => drag(e, "down")}
      onPointerMove={(e) => {
        drag(e, "move");
        if (onHover) {
          const [x, y] = xy(e);
          onHover({ x, y });
        }
      }}
      onPointerLeave={() => onHover?.(null)}
      onPointerUp={(e) => drag(e, "up")}
      onContextMenu={(e) => {
        e.preventDefault();
        toImage(e, 0);
      }}
    >
      <img src={imageUrl} alt="Uploaded photo" draggable={false} />
      {base}
      {overlayUrl && <img src={overlayUrl} alt="" style={{ opacity: overlayOpacity }} draggable={false} />}
      {maskUrl && <img src={maskUrl} alt="" draggable={false} />}
      {children}
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
        {outline && <polygon points={outline.map((p) => p.join(",")).join(" ")} className="outline" />}
        {outline &&
          handles &&
          outline.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={Math.max(width, height) * 0.009} className="handle" />)}
        {markers.map((m, i) => (
          <g key={`m${i}`}>
            <circle cx={m.x} cy={m.y} r={Math.max(width, height) * 0.012} className={m.selected ? "light-marker on" : "light-marker"} />
            <circle cx={m.x} cy={m.y} r={Math.max(width, height) * 0.005} className="light-core" />
          </g>
        ))}
        {clicks.map((c, i) => (
          <circle
            key={i}
            cx={c.x}
            cy={c.y}
            r={Math.max(width, height) * 0.007}
            className={c.label ? "click include" : "click exclude"}
          />
        ))}
      </svg>
    </div>
    </div>
  );
}
