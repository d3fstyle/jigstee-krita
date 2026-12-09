# Jigstee Krita 6 Plugin — Design

## Goal

Port the Jigstee screen-print color separation engine into a Krita 6 Python plugin that processes the active paint layer and writes a named group of ink plates above it.

## Decisions

- **UI:** Extension + PyQt6 dialog styled with scoped QSS (zen look; no extra UI stack).
- **Engine:** 1:1 port of the automatee/Jigstee TypedArray pipeline to NumPy; heavy work on a QThread.
- **Dependencies:** NumPy only (no Pillow). PyQt6 and LibKis ship with Krita.
- **Feature parity (no paywall):** auto/manual palette, merge/rename, per-ink LPI/angle/shape screen, trap/edge/white-choke settings, thumbnail preview, Calculate / Apply screen / Apply to document.
- **Per-ink screen:** `PaletteColor` stores `lpi`, `angle_deg`, `shape`, `am_enabled`; cell size is `dpi / lpi` from `document.resolution()`.
- **White choke:** erode underbase by `white_choke_px` before trap so stacked plates don’t show a white halo.
- **Output:** group above the target layer; white base included; stack ordered by coverage (more paint at bottom); layer names `{ii}_#{rrggbb}` with `00` = top of stack.

## Architecture

1. Read active paint layer `projectionPixelData` (BGRA → RGBA uint8 NumPy).
2. Extract palette / run separation on QThread (`run_extract_palette`, `run_separation`).
3. Internal print `ink_order` stays luminance light→dark for trap (same as web).
4. On Apply: sort plates by coverage ascending for stack top; create group above target; write paint layers; one `refreshProjection()`.

## Layer write rules

1. Coverage = count of mask pixels `> 0` (includes white base).
2. Sort ascending coverage → index `00…N` from top of stack.
3. Group name: `Jigstee Separation`.
4. Layer name: `f"{i:02d}_#{r:02x}{g:02x}{b:02x}"` (lowercase hex). White base uses `#ffffff`.
5. Pixel write: solid RGB with alpha from binary mask, BGRA layout for `setPixelData`.

## Non-goals

Stripe/paywall, web ZIP export, Cloudflare, Pillow, Krita 5 / PyQt5 dual support.

## Verification

- Pytest on engine modules (halftone, palette, pipeline smoke).
- Manual: large U8 layer in Krita 6 → separate → verify group position, names, coverage order, white base.
