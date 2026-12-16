# Jigstee for Krita

Screen-print **spot-color separation** plugin for **Krita 6**.

It ports the [Jigstee](https://jigstee.d3fstyle.com) separation engine to NumPy, runs on the active paint layer, and writes a named layer group of ink plates (plus a white base) above that layer — ready for screen-print workflows.

## What it does

1. Reads the **active paint layer** (U8 recommended) and document **DPI**.
2. Builds an **auto** or **manual** ink palette.
3. Classifies pixels into ink plates with **per-ink** AM screen (LPI, angle, shape), edge/density logic, **white-base choke**, then **trap**.
4. Caches the result so you can tweak trap or screen knobs without always recomputing from scratch.
5. On **Apply to document**, creates a group `Jigstee Separation` with layers named `00_#rrggbb`, `01_#…`, … (least coverage on top; white base is `#ffffff`).

Preview zoom is display-only (**Fit** / **100%** buttons; mouse wheel up to **200%**). **Calculate always runs at full document resolution.**

![Jigstee dialog — preview, palette, and screen settings](docs/images/dialog-screenshot.png)

## How to use

1. Select a **paint layer** in Krita (U8 recommended).
2. Open **Tools → Scripts → Jigstee Color Separation…**
3. Choose palette mode and tune settings (below).
4. **Calculate** — full separation at document resolution; preview updates; result is cached.
5. Tweak screen/trap knobs → **Apply screen settings** (reuses cache when possible; button turns amber when settings drifted).
6. **Apply to document** — writes the `Jigstee Separation` group above the target layer.

### Palette

| Control | What it does |
|---------|----------------|
| **Auto / Manual** | Auto extracts inks from the layer. Manual: click the preview to sample colors (max 10). |
| **Max** | Cap on how many colors Auto will keep (1–10). |
| **Merge** | Combine selected swatches into one ink (inherits screen settings from the keeper / first ink). |
| **Rename** | Label a selected swatch. |
| **Remove** | Drop selected swatches (also <kbd>Delete</kbd>). |
| **Clear picks** | Wipe the manual palette. |

### Screen (per ink)

Pick an ink in the combo, then tune that plate’s screen. New inks get staggered angles (`15° / 45° / 75° / 0° / 30° / 60°`…) to reduce moiré. Default LPI is 45; shape is Circle; AM is on.

| Setting | What it does |
|---------|----------------|
| **Ink** | Which palette color’s screen you are editing. |
| **LPI** | Lines per inch. Converted with the document DPI: `cell_px = max(2, dpi / lpi)`. Higher LPI = finer screen. |
| **Angle°** | Screen angle for that ink (0–90°). |
| **Shape** | AM spot: Circle, Ellipse (~2:1), Square, Line, Diamond, or **Custom** (SVG silhouette). |
| **SVG** | (Custom only) Browse to a `.svg`; filled paths are rasterized to a 1024² stamp and merged into one spot shape. |
| **Rot. jitter** | (Custom only) Extra per-cell rotation `0–180°` (deterministic). `0` keeps all spots aligned to the screen angle. |
| **Enable AM** | When off, that ink prints solid coverage (no halftone). |

A read-only hint shows the resulting cell size at the document DPI (e.g. `cell ≈ 6.7 px @ 300 dpi`).

### Globals

| Setting | What it does |
|---------|----------------|
| **Trap px** | Overlap between stacked inks (choke + dilate) so gaps don’t show when printing. `0` disables trap. Cheap to re-apply from cache when only this changes. |
| **White choke px** | Erode the white underbase so it doesn’t show as a halo around the design when all plates are visible. `0` disables. Changing this requires a full re-separate (not trap-only). |
| **Edge max px** | Max stroke/edge thickness (px) treated as a hard edge for soft/blend zones. |
| **Solid dist** | Color-distance threshold: how close a pixel must be to a palette color (or a two-ink mix) to count as solid / valid blend vs “uncertain”. Higher = more forgiving matching. |
| **Merge thr** | Auto palette: how aggressively nearby colors merge into one ink. Higher = fewer, broader colors. |

### Actions

| Button | What it does |
|--------|----------------|
| **Reload active layer** | Re-read the currently selected paint layer (captures document DPI). |
| **Calculate** | Run the full pipeline; cache plates + preview. |
| **Apply screen settings** | Recompute from cache (trap-only if only trap changed; full re-separate if classify / screen / choke / palette changed). Turns **amber** when the UI has drifted from the cache. |
| **Apply to document** | Write cached plates into the document. If the UI drifted from the cache, applies the delta first. |

### Preview

| Control | What it does |
|---------|----------------|
| **Fit** | Zoom to fit the preview pane (capped at 100%). |
| **100%** | Zoom to 1:1. |
| **Wheel** | Zoom between fit and **200%**; the percentage label updates live. |

Preview controls never change separation resolution.

## How it works

```
Active layer (BGRA → RGBA) + document DPI
        │
        ▼
 Palette (auto extract or manual sample)
   · per-ink LPI / angle / shape / AM
        │
        ▼
 White underbase (+ optional choke)
        │
        ▼
 Classify (AM screen per ink) → cleanup → key density → gap fill
        │
        ▼
 Stack trap
        │
        ▼
 Cached plates → write group above target layer
```

- **Engine:** pure NumPy pipeline under `jigstee_krita/engine/` (palette, assign, cleanup, halftone, trap, …).
- **UI:** PyQt6 dialog (ships with Krita 6) under `jigstee_krita/ui/` — palette on top; Screen + Globals in two columns; actions below.
- **Threading:** heavy work runs on a `QThread` so the UI stays responsive.
- **Cache:** trap-only recompute when only `trap_px` changed; full re-separate when classify / per-ink screen / white choke / palette / DPI change.

Optional **Numba** accelerates chamfer distance and trap dilation. Without it, those stages stay correct but much slower on large images.

## Requirements

| Item | Notes |
|------|--------|
| **Krita 6** | Uses PyQt6 / LibKis. Krita 5 (PyQt5) is not supported. |
| **NumPy** ≥ 1.24 | **Not** bundled with Krita — you must install it where Krita’s Python can import it. |
| **Numba** (recommended) | JIT for chamfer / trap. Install next to NumPy. |
| **Python** | Match the **major.minor** of Krita’s embedded interpreter when installing wheels (especially on Windows). |

Check Krita’s Python version: open **Tools → Scripts → Scripter** and run:

```python
import sys
print(sys.version)
```

## Install

You need two things in Krita’s `pykrita` folder:

1. Plugin package: `jigstee_krita/` + `jigstee_krita.desktop`
2. Dependencies: `numpy` (and ideally `numba`) importable by Krita

### Find the `pykrita` folder

In Krita: **Settings → Manage Resources… → Open Resources Folder**, then open (or create) the `pykrita` subfolder.

Default locations:

| OS | Path |
|----|------|
| **Linux** | `~/.local/share/krita/pykrita` |
| **Windows** | `%APPDATA%\krita\pykrita` |
| **macOS** | `~/Library/Application Support/krita/pykrita` |

**Flatpak (Linux):** often  
`~/.var/app/org.kde.krita/data/krita/pykrita`  
Use the Resources Folder button if unsure.

After copying files, **restart Krita**, then enable the plugin (see below).

---

### Linux

From a clone of this repo:

```bash
# 1) Plugin (symlink — good for development)
KRITA_PY="${KRITA_PY:-$HOME/.local/share/krita/pykrita}"
mkdir -p "$KRITA_PY"
ln -sfn "$(pwd)/jigstee_krita" "$KRITA_PY/jigstee_krita"
ln -sfn "$(pwd)/jigstee_krita.desktop" "$KRITA_PY/jigstee_krita.desktop"

# 2) Dependencies where Krita can import them
python3 -m pip install --upgrade pip
python3 -m pip install "numpy>=1.24" "numba>=0.59" --target "$KRITA_PY"
```

Copy instead of symlink if you prefer a fixed install:

```bash
cp -a jigstee_krita jigstee_krita.desktop "$KRITA_PY/"
```

If you use a distro/AppImage/Flatpak build, prefer the Resources Folder path and a `python3`/`pip` whose version matches Krita’s interpreter when possible.

---

### Windows

1. Clone or download this repository.
2. Copy into `%APPDATA%\krita\pykrita`:
   - the whole folder `jigstee_krita`
   - the file `jigstee_krita.desktop`

PowerShell example (run from the repo root):

```powershell
$KritaPy = Join-Path $env:APPDATA "krita\pykrita"
New-Item -ItemType Directory -Force -Path $KritaPy | Out-Null
Copy-Item -Recurse -Force .\jigstee_krita $KritaPy\
Copy-Item -Force .\jigstee_krita.desktop $KritaPy\
```

3. Install NumPy (+ Numba) **into that same folder**, with a Python that matches Krita’s version (see Scripter check above):

```powershell
python -m pip install --upgrade pip
python -m pip install "numpy>=1.24" "numba>=0.59" --target $KritaPy
```

If `python` is the wrong version, use the matching launcher (e.g. `py -3.10` or `py -3.11`) so the wheels match Krita’s embedded interpreter.

On Windows, binary wheels must match both **Python version** and **architecture** (64-bit Krita → 64-bit packages).

---

### Enable the plugin

1. Restart Krita.
2. **Settings → Configure Krita → Python Plugin Manager**
3. Enable **Jigstee Color Separation**
4. Restart again if the menu entry does not appear.
5. Open **Tools → Scripts → Jigstee Color Separation…**

If NumPy is missing, the plugin shows a warning dialog instead of opening the UI.

## Output

- Group name: `Jigstee Separation` (placed above the target layer)
- Layer names: `{ii}_#{rrggbb}` (lowercase hex), index `00` = top of stack
- Stack order: ascending coverage (more paint toward the bottom)
- White base layer uses `#ffffff` (optionally choked by **White choke px**)

## Development / tests

Engine and cache logic can be tested **outside** Krita:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,fast]"
pytest
python scripts/bench_separation.py
```

Layout:

```
jigstee_krita/
  engine/     # NumPy separation pipeline
  ui/         # PyQt6 dialog + widgets
  plugin.py   # Krita Extension / menu action
  worker.py   # background jobs
  …
tests/
scripts/
docs/design.md
docs/superpowers/specs/   # feature design notes
```

Architecture notes: [docs/design.md](docs/design.md).

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| Plugin missing in Plugin Manager | Confirm both `jigstee_krita/` and `jigstee_krita.desktop` are in `pykrita`, then restart. |
| “NumPy is required” | `pip install numpy --target <pykrita>`; match Krita’s Python version. |
| Import / ABI errors on Windows | Reinstall NumPy/Numba with the same Python major.minor as Krita’s Scripter. |
| Very slow Calculate | Install Numba into `pykrita`; first run pays a JIT compile cost. |
| Flatpak can’t see packages | Install into the Flatpak resources `pykrita`, not only `~/.local/share/…`. |
| White halo around design | Raise **White choke px** (≈1–2 at 300 dpi) and **Apply screen settings**. |
| Moiré between plates | Give each ink a different **Angle°** (defaults are already staggered) and/or vary **LPI** / **Shape**. |

## License

[MIT](LICENSE) — Copyright (c) 2026 Jorge.

The engine logic is a NumPy port of the [Jigstee](https://jigstee.d3fstyle.com) frontend separator.
