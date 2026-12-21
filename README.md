# DelveForge

DelveForge (`delveforge`) is an offline Windows 11 + CUDA desktop workbench and CLI that turns a third-party tabletop RPG dungeon PDF into four ready-to-play outputs:

1. A spoiler-free `player_map.png` with room numbers, secret (`S`), and trap (`T`) labels scrubbed cleanly off the floor texture.
2. A Universal VTT file (`map.dd2vtt`) with detected grid spacing (`pixels_per_grid`), vectorized `line_of_sight` walls (extracted natively from PDF vector drawings when present, with seamless raster fallback) free of interior grid clutter, and doorway `portals`.
3. A Foundry VTT v11-v14 compatible module (`foundry_module.zip`) bundling `module.json`, `packs/scenes.json`, `packs/journals.json`, linked `Note` pins (`entryId` -> `JournalEntry`), planar room `Region` polygons, spatially linked `AmbientLight` sources and locked doors (`ds=2`), a world-importer script (`scripts/delveforge-import.mjs`), and an opt-in Foundry v14 live push client.
4. An Obsidian Markdown vault (`obsidian/`) with room notes, `> [!quote] Read Aloud` callouts, statblock tables, and `[[wikilinks]]`.

![DelveForge Workbench](docs/workbench.png)

## Why it exists

Existing Foundry PDF tools like Bindery require Foundry v14+ and stop at extracting raw images and tokens, leaving GMs to manually paint out room numbers, trace walls, place doors, and copy-paste room keys. Existing CV wall tracers like Auto-Wall assume you already extracted a clean map and frequently emit false walls along battlemap grid lines. DelveForge runs the full PDF-to-tabletop pipeline locally on your own files with zero paid API keys or cloud uploads.

## Requirements

- Python 3.12 or 3.13 (`>=3.12,<3.14` so Windows PaddlePaddle wheels resolve cleanly).
- Optional NVIDIA GPU (verified on Windows 11 + RTX 4090) for local `PaddleOCR-VL-1.8`, `PP-DocLayoutV4`, `facebook/sam2.1-hiera-large`, and `Big-LaMa` inference.
- CPU and weight-free heuristic mode (`--no-ai`) works offline without downloaded neural weights.

## Installation

Create a clean Python 3.12 virtual environment and install DelveForge:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install delveforge
```

### Windows GPU Setup (RTX 4090 / CUDA 12.6)

If you want full local GPU acceleration for `PaddleOCR-VL-1.8`, `SAM 2.1`, and `Big-LaMa` in the same Windows process:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install delveforge
# Align cuDNN 9.10.2 across torch cu126 and paddlepaddle-gpu so both load in one process on Windows
pip install --no-deps nvidia-cudnn-cu12==9.10.2.21
# Optional: upstream simple-lama-inpainting (DelveForge also includes a built-in big-lama.pt TorchScript fallback)
pip install --no-deps simple-lama-inpainting
```

From a local source checkout:

```powershell
pip install --no-deps -e .
```

## Usage

### 1. CLI Build

```powershell
delveforge build adventure.pdf --out ./out
```

Key flags:

- `--page N`: Force map extraction from 1-based PDF page `N`.
- `--grid-size N`: Override detected `pixels_per_grid` (e.g., `64` or `70`).
- `--wall-thresh N`: Grayscale wall darkness threshold (`0..255`, default `95`).
- `--wall-thickness N`: Minimum wall stroke width in pixels (`default 3`, suppresses `1px` grid lines and artistic hatching).
- `--use-layout-deform`: Opt in to `PP-DocLayoutV4` geometric roll/shear/perspective correction on photographed or skewed PDF pages.
- `--ocr-mode {auto,paddle,pymupdf}`: `auto` uses PyMuPDF on selectable-text pages and routes image-only scanned pages to `PaddleOCR-VL-1.8`. `paddle` forces `PaddleOCR-VL-1.8` on all prose pages.
- `--no-ai`: Skip neural models and run fast deterministic OpenCV Telea inpainting + morphological masking.
- `--no-vector-walls`: Bypass native PDF vector wall extraction (`page.get_drawings()`) and force raster wall tracing.
- `--foundry-url URL`: Opt-in Foundry VTT v14 live push endpoint (pairs with `--foundry-token`, `--foundry-world`, and `--foundry-dry-run`).
- `--json`: Emit machine-readable build summary JSON.

### 2. Interactive Canvas Workbench

```powershell
delveforge serve --pdf adventure.pdf --out ./out --port 8765
```

Or start without a PDF (`delveforge serve`) and drag-and-drop / upload from the browser at `http://127.0.0.1:8765`.

Inside the workbench:

- Drag the orange `DM Map` / `Player` split divider to inspect scrubbed map labels pixel-for-pixel.
- Switch to `Select / Drag` to reposition any pin or wall/door endpoint (`Snap 1/2 Grid` snaps walls to grid lines) or edit pin labels, kinds (`room`/`secret`/`trap`), room links, and secret door toggles in the Inspector.
- Use `Scrub Brush` + `Brush px` (with `Undo Scrub`) to interactively paint over any missed label on `player_map.png` and inpaint via Big-LaMa or Telea without resetting your zoom.
- Use `Add Pin`, `Draw Wall`, `Draw Door`, or `Eraser` (to mask out unwanted border hatching) and hit `Re-Trace Walls` or `Save & Export`.
- Download `player_map.png`, `map.dd2vtt`, `foundry_module.zip`, `obsidian_vault.zip`, or `pins.json` directly from the sidebar.

### Real End-to-End Output

Measured on a 4-page scanned dungeon PDF (`1024x1024` hatched gridded map with `64 px` grid, room markers `1`, `2`, `3`, secret marker `S` -> `S1`, 2-column room keys across page breaks, and statblock table) running on Windows 11 + RTX 4090:

```text
GPU_BUILD_DONE in 39.37s
  ocr_engine: paddleocr-vl-1.8
  inpaint_method: lama
  selected_candidate: p2_emb1 1024 x 1024
  grid: {'grid_type': 'square', 'pixels_per_grid': 64, 'offset_x': 0.0, 'offset_y': 0.0, 'confidence': 1.0}
  rooms: [('1', '1. Flooded Cistern', 1, 1, 0), ('2', '2. Guarded Crypt', 0, 2, 1), ('3', '3. Bone Vault', 0, 1, 0), ('S1', 'S1. Hidden Ossuary', 0, 1, 0)]
  pins: [('pin_1', '3', '3', 704.0, 704.0, 'dfj0000000000003'), ('pin_2', '2', '2', 703.5, 320.0, 'dfj0000000000002'), ('pin_3', '1', '1', 318.5, 480.0, 'dfj0000000000001'), ('pin_4', 'S', 'S1', 486.5, 704.0, 'dfj0000000000004')]
  walls: 11 portals: 3
```

## Importing into Foundry VTT (v11-v14)

Unzip `foundry_module.zip` into your Foundry `Data/modules/<module-id>/` directory, enable the module in your world, and click the `Import <Adventure>` button added to the Scenes Directory header. The bundled `scripts/delveforge-import.mjs` script creates the `JournalEntry` documents and `Scene` (including walls, doors, secret doors, and linked Note pins) with `keepId: true`, adapting `grid` schema automatically for v11 vs v12-v14.

## Limitations (v1 Scope)

- Scoped to single-PDF dungeon/location adventures with 2D top-down maps and numbered room keys (`1.`, `1A.`, `Area 4`, `Room 12`, `S1.`).
- Isometric maps, multi-book campaign linking, live Foundry WebSocket sessions, and system-specific 5e/PF2e Actor/Item compendium generation remain out of scope (opt-in Foundry v14 REST/relay live push is supported via `--foundry-url` and `POST /api/foundry/push`).
- Foundry module packs ship as `packs/scenes.json` and `packs/journals.json` loaded by `scripts/delveforge-import.mjs` rather than pre-compiled binary LevelDB directories.
- First-time neural runs download `PP-DocLayoutV4`, `PaddleOCR-VL-1.8`, `facebook/sam2.1-hiera-large`, and `big-lama.pt` from Hugging Face / GitHub releases (`--no-ai` works fully offline with zero weights).

## Support

If DelveForge saves your table prep time, consider [sponsoring development on GitHub Sponsors](https://github.com/sponsors/Booyaka101).

## Distribution

The single best first distribution step is building the sdist and wheel with `python -m build` and uploading to PyPI (`twine upload dist/*`), paired with a GitHub Release attaching the wheel and portable zip bundle.
