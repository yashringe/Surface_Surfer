# SurfaceType

Select a real surface in any photo and write on it: the writing follows the surface's
perspective, keeps its texture and lighting, and stays behind whatever stands in front of it.

Architecture and plan: see the "SurfaceType: architecture and MVP plan" doc.

## Status: milestone 2 (select a surface and write on it)

- Upload any photo; the service analyses it once and caches the result.
- Click a surface, press "Write on this surface", and type. The text is laid out in the
  surface's own coordinates and rendered live (WebGL) in perspective, lit by the surface's
  own light, with its texture showing through the paint, and only where the surface is
  visible. Drag the text to move it; drag a white corner to fix the surface outline.
- "Export PNG" saves the full-resolution result.
- Debug overlays: depth, normals, geometry confidence, albedo, shading, line segments
  coloured by vanishing point.
- Select a surface by clicking (left click includes, right click or Shift+click excludes).
- "Find wall" selects walls automatically when SAM 3 is installed.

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
# 1. Backend
cd backend
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
uvicorn surfacetype.api:app --port 8000 --reload

# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

On macOS or Linux use `source ../.venv/bin/activate` instead of the `Activate.ps1` line.

## Turn on the learned models

On a laptop without an NVIDIA GPU (about 1 GB of downloads; the weights download from
Hugging Face on first use):

```powershell
cd backend
..\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models]"
pip install --no-deps "moge @ git+https://github.com/microsoft/MoGe.git"
pip install "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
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
