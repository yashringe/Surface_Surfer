# SurfaceType

Select a real surface in any photo and write on it: the writing follows the surface's
perspective, keeps its texture and lighting, and stays behind whatever stands in front of it.

Architecture and plan: see the "SurfaceType: architecture and MVP plan" doc.

## Status: milestone 3 (every surface found, flat and curved writing, drawing)

- Upload any photo; the service analyses it once and caches the result.
- With a depth model, every visible surface is found and outlined: each side of a building,
  a roof, the ground, a tree in front, a curtain. Point at one to see what it is (flat or
  curved, which way it faces, how far). Click to select it, Shift+click to add or remove
  another, right click to cut something out (a window, a sign). Then "Finalise surface and
  write".
- Flat surfaces get their perspective from their own lines (brick courses, roof and ground
  edges) and their size in metres from depth. Curved surfaces (cloth, awnings, columns) get
  coordinates that run over their folds, so writing wraps round them.
- Write text, or switch to Draw and scribble with the mouse or a pen: both are laid out in
  the surface's own coordinates and rendered live (WebGL), lit by the surface's light, with
  its texture showing through, and only where the surface is visible. Drag the text to move
  it; on flat surfaces, drag a white corner to fix the outline.
- Draped cloth, skin and other soft surfaces: a surface whose normals fan out (folds) counts
  as curved even when it lies roughly in one plane. The photo's light and shade give a fold
  relief map on top of the depth model, which rounds fine folds off. Rows of writing bend over
  diagonal folds (the coordinates are measured in a frame laid on each bit of surface), and
  writing stops cleanly where a fold hides the cloth behind it instead of smearing. Ink keeps
  the fabric's light and shade. "follow folds" scales the folds: middle as measured, left
  ironed flat, right deeper. Scribbles drape too ("drape over folds", on by default): a line
  is drawn on the cloth laid flat and the folds bend it; switch it off to ink exactly under
  the pointer. Right-click and drag a drawing to move it (strokes that touch move together);
  it is drawn afresh where it lands, with that spot's folds, light and texture.
- Paint with light: add up to 8 lights, each floating in front of the point you click. They
  light the scene through its normals (bumped by the fold relief), with a glossy highlight,
  and cast shadows by ray marching through the depth map.
- Write on as many surfaces as you like ("Done, write on another surface"); Undo and Redo
  (Ctrl+Z, Ctrl+Y) step through every stroke, text change, light and finished surface.
- "Export PNG" saves the full-resolution result.
- Debug overlays: depth, normals, geometry confidence, albedo, shading, line segments
  coloured by vanishing point.
- Without a depth model, select by clicking (left click includes, right click or
  Shift+click excludes); "Find wall" works when SAM 3 is installed.

Every learned model has a classical fallback, so the app runs on any laptop:

| Part | Laptop CPU (`.[models]`) | NVIDIA GPU (`.[gpu-models]`) | Nothing installed |
| --- | --- | --- | --- |
| Selection | SAM 2.1 tiny: clicks and boxes | SAM 3: clicks, boxes, "Find wall" | GrabCut with a colour model |
| Geometry | MoGe-2 small: depth, normals, field of view | MoGe-2 large | Focal length from vanishing points only |
| Albedo / shading | Guided-filter split | Same | Same |

The header of the app shows which backend is active (hover it for the reason).

## Run it (Windows, PowerShell)

Needs Python 3.11+ and Node 20+.

```powershell
# 1. Backend (first time only: create the environment and install)
cd backend
python -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# start it
..\.venv\Scripts\python.exe -m uvicorn surfacetype.api:app --port 8000 --reload

# 2. Frontend (second terminal)
cd frontend
npm.cmd install
npm.cmd run dev
```

These call the environment's programs directly, so they work even where PowerShell blocks
scripts (the default on Windows, which stops `Activate.ps1` and the `npm` shim). If you
prefer activating, run `Set-ExecutionPolicy -Scope Process Bypass` first; it lasts only for
that window.

Open http://localhost:5173.

On macOS or Linux use `../.venv/bin/python` in place of `..\.venv\Scripts\python.exe`, and `npm` in place of `npm.cmd`.

## Turn on the learned models

On a laptop without an NVIDIA GPU (about 1 GB of downloads; the weights download from
Hugging Face on first use):

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
..\.venv\Scripts\python.exe -m pip install -e ".[models]"
..\.venv\Scripts\python.exe -m pip install --no-deps "moge @ git+https://github.com/microsoft/MoGe.git"
..\.venv\Scripts\python.exe -m pip install "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
```

(MoGe is installed without its own dependency list because that list includes GPU-only
packages; `utils3d_moge` is the one piece of it MoGe-2 needs, pinned to MoGe's version.)

Restart the backend. After the first photo, the header should show
`sam2.1 (sam2.1-hiera-tiny) on cpu` and `moge-2-vits-normal on cpu`. Expect a few seconds
of analysis per photo; clicks afterwards take a fraction of a second.

With an NVIDIA GPU, install the CUDA build of torch from https://pytorch.org/get-started/locally/
and use `pip install -e ".[gpu-models]"`. SAM 3 weights need you to accept Meta's licence on
Hugging Face first, then `hf auth login`.
Settings are environment variables (or a `backend/.env` file):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SURFACETYPE_SEGMENTER` | `auto` | `auto`, `sam3`, `sam2` or `classic` |
| `SURFACETYPE_GEOMETRY` | `auto` | `auto`, `moge` or `classic` |
| `SURFACETYPE_DEVICE` | `auto` | `auto`, `cuda`, `cpu` |
| `SURFACETYPE_MOGE_MODEL` | `auto` | small on CPU, large on GPU, or any MoGe-2 checkpoint |
| `SURFACETYPE_DATA_DIR` | `data` | where uploads and analysis layers are cached |

## Tests

```powershell
cd backend
pytest
```

Tests run on a synthetic building photo with known geometry (`backend/tests/synthetic.py`):
vanishing point accuracy, wall selection without the downpipe, exclude clicks, the albedo and
shading split, and the HTTP API end to end.

## Layout

```
backend/surfacetype/
  api.py            HTTP routes
  pipeline.py       one-time scene analysis per photo
  store.py          uploads and cached layers on disk
  anchor.py         planar Surface Anchor: corners, plane, homography, visibility
  render.py         reference paint compositor (the browser shader mirrors it)
  models/           SAM 2.1, SAM 3 and MoGe adapters, classical fallbacks, registry
  vision/           line and vanishing point detection, albedo/shading split, filters
frontend/src/
  App.tsx           upload, selection tools, analysis panel
  Viewer.tsx        photo with overlays, clicks and drags
  Compositor.tsx    WebGL renderer: text in surface space, painted with the surface's light
  geometry.ts       homography helpers
  api.ts            typed API client
```
