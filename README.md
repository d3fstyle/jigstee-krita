# Jigstee for Krita

Screen-print **spot-color separation** plugin for **Krita 6**.

It ports the [Jigstee](https://jigstee.d3fstyle.com) separation engine to NumPy, runs on the active paint layer, and writes a named layer group of ink plates (plus a white base) above that layer — ready for screen-print workflows.

## What it does

1. Reads the **active paint layer** (U8 recommended).
2. Builds an **auto** or **manual** ink palette.
3. Classifies pixels into ink plates, applies density / edge / screen settings, then **trap**.
4. Caches the result in memory so you can tweak trap or screen knobs without always recomputing from scratch.
5. On **Apply to document**, creates a group `Jigstee Separation` with layers named `00_#rrggbb`, `01_#…`, … (least coverage on top; white base is `#ffffff`).

Preview zoom (Fit ↔ 100%) is display-only. **Calculate always runs at full document resolution.**

## How it works

```
Active layer (BGRA → RGBA)
        │
        ▼
 Palette (auto extract or manual sample)
        │
        ▼
 Classify → cleanup → key density → gap fill
        │
        ▼
 Stack trap  (+ optional AM / screen knobs)
        │
        ▼
 Cached plates → write group above target layer
```

- **Engine:** pure NumPy pipeline under `jigstee_krita/engine/` (palette, assign, cleanup, halftone, trap, …).
- **UI:** PyQt6 dialog (ships with Krita 6) under `jigstee_krita/ui/`.
- **Threading:** heavy work runs on a `QThread` so the UI stays responsive.
- **Cache:** trap-only recompute when only `trap` changed; full re-separate when classify/screen/palette settings change.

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

## Usage

1. Select a **paint layer** (U8 recommended).
2. Choose **Auto** or **Manual** palette (manual: click the preview to sample colors; remove with the palette list).
3. Adjust merge / max colors / trap / screen-related knobs as needed.
4. **Calculate** — runs the full pipeline; preview updates; result stays cached.
5. **Apply screen settings** — reuses the cache (trap-only or full re-separate depending on what changed).
6. **Apply to document** — writes the cached plates. If the UI diverged from the cache, it applies the delta first, then writes.

## Output

- Group name: `Jigstee Separation` (placed above the target layer)
- Layer names: `{ii}_#{rrggbb}` (lowercase hex), index `00` = top of stack
- Stack order: ascending coverage (more paint toward the bottom)
- White base layer uses `#ffffff`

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

## License

Add a `LICENSE` file before publishing if you want a clear open-source grant. The engine logic is a NumPy port of the Jigstee / automatee frontend separator.
