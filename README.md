<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
    <img alt="DelveForge: Offline dungeon PDF to spoiler-free player map, UVTT walls, Foundry VTT module, and Obsidian vault." src=".github/assets/banner-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34" /></picture></a>&nbsp;&nbsp;
  <a href="#workbench"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Workbench" src=".github/assets/btn-2-light.svg" height="34" /></picture></a>&nbsp;&nbsp;
  <a href="https://github.com/Booyaka101/delveforge/releases/tag/v1.3.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="Release v1.3.0" src=".github/assets/btn-3-light.svg" height="34" /></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/delveforge/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/delveforge/ci.yml?branch=main&style=flat-square&label=CI&labelColor=181816&color=1f6f4a" /></a>
  <a href="https://pypi.org/project/delveforge/"><img alt="PyPI" src="https://img.shields.io/pypi/v/delveforge?style=flat-square&label=PYPI&labelColor=181816&color=c24d2c" /></a>
  <img alt="Python 3.12-3.13" src="https://img.shields.io/badge/PYTHON-3.12--3.13-5c5a54?style=flat-square&labelColor=181816" />
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/Booyaka101/delveforge?style=flat-square&label=LICENSE&labelColor=181816&color=5c5a54" /></a>
  <a href="https://github.com/sponsors/Booyaka101"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/SPONSOR-GITHUB-c24d2c?style=flat-square&labelColor=181816" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#workbench">Workbench</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>
</p>

DelveForge (`delveforge`) is an offline Windows 11 + CUDA desktop workbench and CLI that converts a third-party tabletop RPG dungeon PDF into four ready-to-play outputs with zero paid API keys or cloud uploads:

| Artifact | What It Produces |
| :--- | :--- |
| `player_map.png` | Spoiler-free battlemap with room numbers, secret (`S`), and trap (`T`) labels scrubbed cleanly off the floor texture. |
| `map.dd2vtt` | Universal VTT file with detected grid spacing (`pixels_per_grid`), vectorized `line_of_sight` walls (native PDF vector drawings when present, raster fallback), doorway `portals`, and dynamic `lights` converted from extracted room light sources. |
| `foundry_module.zip` | Foundry VTT v11-v14 module bundling `module.json`, `packs/scenes.json`, `packs/journals.json`, linked `Note` pins (`entryId` -> `JournalEntry`), planar room `Region` polygons, spatially linked `AmbientLight` sources, locked doors (`ds=2`), `scripts/delveforge-import.mjs`, and opt-in Foundry v14 live push. |
| `obsidian/` | Markdown vault with room notes, `> [!quote] Read Aloud` callouts, statblock tables, adjacent-room `[[wikilinks]]`, lighting, locked entry DCs, and `> [!warning] Trap` callouts. |

Existing Foundry PDF tools like Bindery require Foundry v14+ and stop at extracting raw images and tokens, leaving GMs to paint out room numbers, trace walls, place doors, and copy-paste room keys. Existing CV wall tracers like Auto-Wall assume an already clean map and frequently emit false walls along battlemap grid lines. DelveForge runs the full PDF-to-tabletop pipeline locally on your own files.

<p align="center">
  <img alt="DelveForge Workbench showing DM/Player split slider, vector walls, doors, pins, and room keys" src="docs/workbench.png" width="100%" />
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
    <img alt="DelveForge CLI build and serve terminal replay" src=".github/assets/demo-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
    <img alt="" src=".github/assets/divider-light.svg" width="100%" />
  </picture>
</p>

## Quick Start

Requires Python 3.12 or 3.13 (`>=3.12,<3.14` so Windows PaddlePaddle wheels resolve cleanly). CPU and weight-free heuristic mode (`--no-ai`) runs offline with zero downloaded neural weights; an optional NVIDIA GPU (verified on Windows 11 + RTX 4090) accelerates local `PaddleOCR-VL-1.8`, `PP-DocLayoutV4`, `facebook/sam2.1-hiera-large`, and `Big-LaMa` inference.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install delveforge

# Convert a dungeon PDF to all four artifacts
delveforge build adventure.pdf --out ./out

# Or launch the interactive Canvas workbench (add --pdf to preload)
delveforge serve --pdf adventure.pdf --out ./out --port 8765
```

Start without `--pdf` (`delveforge serve`) and drag-and-drop or upload a PDF in the browser at `http://127.0.0.1:8765`.

<details>
<summary><strong>Windows GPU Setup (RTX 4090 / CUDA 12.6) &amp; Source Install</strong></summary>

To run `PaddleOCR-VL-1.8`, `SAM 2.1`, and `Big-LaMa` in the same Windows process with CUDA 12.6:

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

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
    <img alt="" src=".github/assets/divider-light.svg" width="100%" />
  </picture>
</p>

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
    <img alt="DelveForge 5-stage pipeline: PDF Ingest, OCR and Parse, Scrub and Walls, Topology, Export" src=".github/assets/pipeline-light.svg" width="100%" />
  </picture>
</p>

1. **PDF Ingest** extracts embedded raster maps and native PDF vector drawings (`page.get_drawings()`), scoring candidates by dual-axis periodicity.
2. **OCR & Parse** reads selectable-text pages with PyMuPDF and routes scanned pages to `PaddleOCR-VL-1.8` (optional `PP-DocLayoutV4` deformation correction via `--use-layout-deform`).
3. **Scrub & Walls** masks and inpaints room numbers, secret markers (`S`), and traps (`T`) with `SAM 2.1` + `Big-LaMa` (or Telea in `--no-ai` mode), and extracts walls natively from PDF vectors with seamless raster fallback.
4. **Topology** polygonizes rooms via `shapely.ops.polygonize` (with pure-Python planar half-edge fallback), exporting `topology.json` and linking pins, locked doors, lights, and traps to enclosing room polygons.
5. **Export** writes `player_map.png`, `map.dd2vtt`, `foundry_module.zip`, and `obsidian/` (plus optional Foundry v14 live push via `--foundry-url` or `POST /api/foundry/push`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
    <img alt="" src=".github/assets/divider-light.svg" width="100%" />
  </picture>
</p>

## Workbench

Inside the browser workbench at `http://127.0.0.1:8765`:

- Drag the orange `DM Map` / `Player` split divider to inspect scrubbed map labels pixel-for-pixel.
- Switch to `Select / Drag` to reposition any pin or wall/door endpoint (`Snap 1/2 Grid` snaps walls to grid lines) or edit pin labels, kinds (`room`/`secret`/`trap`), room links, and secret door toggles in the Inspector.
- Use `Scrub Brush` + `Brush px` (with `Undo Scrub`) to paint over any missed label on `player_map.png` and inpaint via Big-LaMa or Telea without resetting zoom.
- Use `Add Pin`, `Draw Wall`, `Draw Door`, or `Eraser` (to mask unwanted border hatching), toggle `Vector Walls` and `Regions & Lights` overlays, and hit `Re-Trace Walls` or `Save & Export` (recomputes `topology.json`, `.dd2vtt` lights, Foundry regions, and Obsidian links).
- Open `Foundry v14 Push` in the sidebar to validate (`Dry Run`) or push journals, walls, lights, and regions directly to `POST /api/foundry/push`.
- Download `player_map.png`, `map.dd2vtt`, `foundry_module.zip`, `obsidian_vault.zip`, `pins.json`, or `topology.json` directly from the sidebar.

| Shortcut | Action |
| :--- | :--- |
| <kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Cmd</kbd>+<kbd>Z</kbd> | Undo last edit |
| <kbd>Delete</kbd> / <kbd>Backspace</kbd> | Delete selected pin, wall, or portal |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
    <img alt="" src=".github/assets/divider-light.svg" width="100%" />
  </picture>
</p>

## Telemetry

Measured on a 4-page scanned dungeon PDF (`1024x1024` hatched gridded map with `64 px` grid, room markers `1`, `2`, `3`, secret marker `S` -> `S1`, 2-column room keys across page breaks, and statblock table) running on Windows 11 + RTX 4090:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
    <img alt="DelveForge RTX 4090 benchmark: 39.37s total build, 1.00 grid confidence at 64 px/sq, 11 walls and 3 portals, 4 rooms and 4 pins" src=".github/assets/metrics-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary><strong>Raw End-to-End GPU Output Log</strong></summary>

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

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
    <img alt="" src=".github/assets/divider-light.svg" width="100%" />
  </picture>
</p>

## Reference

<details>
<summary><strong>CLI Flags (`delveforge build` &amp; `delveforge serve`)</strong></summary>

`delveforge build <pdf> --out <dir>`:

- `--page N`: Force map extraction from 1-based PDF page `N`.
- `--candidate ID`: Explicit map candidate ID (e.g., `p1_emb1`).
- `--dpi N`: Page render DPI for layout/page fallback (default `150`).
- `--grid-size N`: Override detected `pixels_per_grid` (e.g., `64` or `70`).
- `--wall-thresh N`: Grayscale wall darkness threshold (`0..255`, default `95`).
- `--wall-thickness N`: Minimum wall stroke width in pixels (default `3`, suppresses `1px` grid lines and artistic hatching).
- `--no-hatch-filter`: Disable artistic hatch border filtering.
- `--use-layout-deform`: Opt in to `PP-DocLayoutV4` geometric roll/shear/perspective correction on photographed or skewed PDF pages.
- `--ocr-mode {auto,paddle,pymupdf}`: `auto` uses PyMuPDF on selectable-text pages and routes image-only scanned pages to `PaddleOCR-VL-1.8`. `paddle` forces `PaddleOCR-VL-1.8` on all prose pages.
- `--use-map-ocr`: Run PaddleOCR verification on map label crops.
- `--no-ai`: Skip neural models and run fast deterministic OpenCV Telea inpainting + morphological masking.
- `--no-vector-walls`: Bypass native PDF vector wall extraction (`page.get_drawings()`) and force raster wall tracing.
- `--dilate N`: Inpainting mask dilation radius in pixels (default `4`).
- `--foundry-url URL`: Opt-in Foundry VTT v14 live push endpoint (pairs with `--foundry-token`, `--foundry-world`, and `--foundry-dry-run`).
- `--json`: Emit machine-readable build summary JSON.

`delveforge serve`:

- `--pdf PATH`: Optional PDF to pre-load on startup.
- `--out, -o DIR`: Workspace directory for loaded PDF and exports (default `./delveforge_out`).
- `--host HOST`: Bind host (default `127.0.0.1`).
- `--port N`: Bind port (default `8765`).
- `--no-browser`: Do not automatically open the web browser.
- `--no-ai`: Run workbench in lightweight heuristic mode without GPU weights.

</details>

<details>
<summary><strong>Importing into Foundry VTT (v11-v14)</strong></summary>

Unzip `foundry_module.zip` into your Foundry `Data/modules/<module-id>/` directory, enable the module in your world, and click the `Import <Adventure>` button added to the Scenes Directory header. The bundled `scripts/delveforge-import.mjs` script creates the `JournalEntry` documents and `Scene` (including walls, doors, secret doors, and linked Note pins) with `keepId: true`, adapting `grid` schema automatically for v11 vs v12-v14.

</details>

<details>
<summary><strong>Limitations (v1 Scope) &amp; Distribution</strong></summary>

- Scoped to single-PDF dungeon/location adventures with 2D top-down maps and numbered room keys (`1.`, `1A.`, `Area 4`, `Room 12`, `S1.`).
- Isometric maps, multi-book campaign linking, live Foundry WebSocket sessions, and system-specific 5e/PF2e Actor/Item compendium generation remain out of scope (opt-in Foundry v14 REST/relay live push is supported via `--foundry-url` and `POST /api/foundry/push`).
- Foundry module packs ship as `packs/scenes.json` and `packs/journals.json` loaded by `scripts/delveforge-import.mjs` rather than pre-compiled binary LevelDB directories.
- First-time neural runs download `PP-DocLayoutV4`, `PaddleOCR-VL-1.8`, `facebook/sam2.1-hiera-large`, and `big-lama.pt` from Hugging Face / GitHub releases (`--no-ai` works fully offline with zero weights).

**Distribution:** Build the sdist and wheel with `python -m build` and upload to PyPI (`twine upload dist/*`), paired with a GitHub Release attaching the wheel and portable zip bundle.

</details>

## Support

If DelveForge saves your table prep time, consider [sponsoring development on GitHub Sponsors](https://github.com/sponsors/Booyaka101).

Licensed under the [MIT License](LICENSE).
