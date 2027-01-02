# Changelog

## 1.3.0 - 2027-01-02

- Applied the Booyaka Design System v3 theme (Pure Paper light / Crisp Obsidian dark with Signal Terracotta accent) to the local workbench (`static/index.html`) with zero CDN dependencies and flat neutral disabled CTAs.
- Added the 46px Top Instrument Bar, inline hairline telemetry ledger (`MAP`, `GRID`, `WALLS`, `DOORS`, `REGIONS`, `LIGHTS`, `SOURCE`, `INPAINT`), structured rail sections (`01 / SOURCE` through `07 / FOUNDRY V14 PUSH`), and a dedicated `Topology & Exports` stage tab with a room polygon ledger table.
- Added `booyaka:theme` persistence in `localStorage`, `prefers-color-scheme` fallback, same-origin `postMessage` theme sync, and `?embed=1` chrome suppression.
- Added the Environment Diagnostics slide-over drawer wired to `/api/health`, a keyboard shortcuts popover, and bindings for `Ctrl+Enter`, `/`, `?`, `Esc`, `Ctrl+Z`, and `Del` while preserving all existing canvas editing, light glow clipping, and Foundry v14 push controls.

## 1.2.0 - 2027-01-01

- Populated Universal VTT (`.dd2vtt`) `lights` array in `build_dd2vtt_payload()` and `export_dd2vtt()` from extracted `RoomLight` sources (grid-unit positions, range converted at 5 ft per square, hex color without `#`, shadows enabled, non-finite coordinates skipped, optional `room_polygons=None` default preserved).
- Enriched `export_obsidian_vault()` with optional `room_polygons` rendering `## Adjacent Rooms` (`[[Rooms/<stem>|<heading>]]` wikilinks), `## Lighting`, `## Locked Entry`, and `## Traps` (`> [!warning] Trap` callouts), computing note stems before linking so deduplicated room filenames cross-link accurately.
- Fixed `export_from_state()` to always recompute `room_polygons` from edited walls, portals, rooms, and pins, rewrite `topology.json`, persist updated `state["room_polygons"]` and `state["portals"]`, and pass fresh topology into `.dd2vtt`, Foundry, and Obsidian exports.
- Fixed `POST /api/retrace` vector wall loss by extracting a shared `resolve_vector_geometry()` helper and adding optional `use_vector_walls` to `ProcessRequest` and `RetraceRequest` (defaulting to the project's stored preference), and registered `GET /api/download/topology`.
- Fixed failed PDF uploads leaving half-wiped workspaces by staging `POST /api/upload` into a temporary subdirectory, rebasing state paths (including `ingest.pdf_path`), swapping managed artifacts with backup rollback, and releasing corrupt PyMuPDF handles immediately in `open_pdf()` via `raise ... from None`.
- Wired v1.1.0/v1.2.0 controls into the browser workbench (`static/index.html`): `wall_source` and region/light counts in `#projectMeta`, `Vector Walls` toggle, `Regions & Lights` canvas overlay (room-clipped light glows via `Path2D`, trap diamonds), `topology.json` download link, export save-status guard, and collapsible `Foundry v14 Push` form (`dry_run` checked by default) wired to `POST /api/foundry/push`.

## 1.1.0 - 2026-12-21

- Added native PDF vector drawing extraction via PyMuPDF `page.get_drawings()` (`extract_pdf_vector_geometry`, `extract_pdf_map_labels`, `detect_vector_grid`, `trace_walls_from_vectors`), mapping PDF coordinates into map pixels with Liang-Barsky bounds clipping, grid hairline filtering, dark-blueprint detection, filled-bar centerline extraction, Bezier curve/door swing arc handling, endpoint snapping, and collinear merging.
- Bypassed raster wall thresholding automatically when native vector walls are present (`wall_source = "pdf_vector"`), while preserving seamless raster fallback (`wall_source = "raster"`) for scanned PDFs and adding `--no-vector-walls` CLI opt-out.
- Added planar room polygonization (`src/delveforge/topology.py`) via `shapely.ops.polygonize` with an exact pure-Python planar half-edge minimal-face fallback, exporting `topology.json` and Foundry v12-v14 Scene `regions`.
- Added spatial prose feature extraction and room polygon linking (`extract_prose_features`, `link_room_topology`, `build_room_topology`) binding room pins, doorway adjacency, locked doors (with cardinal direction matching and Foundry `ds=2`), room light sources (Foundry `AmbientLight`), and traps directly to enclosing room polygons.
- Added opt-in Foundry VTT v14 live push (`src/delveforge/foundry_live.py`, `FoundryPushConfig`, `FoundryPushResult`, `push_to_foundry_v14`) with injectable HTTP transport for deterministic offline testing, wired into `run_build`, CLI (`--foundry-url`, `--foundry-token`, `--foundry-world`, `--foundry-dry-run`), and FastAPI (`POST /api/foundry/push`).

## 1.0.0 - 2026-12-08

- Initial release of DelveForge (`delveforge`) CLI and local FastAPI Canvas workbench.
- Added PDF ingestion (`pdf_ingest.py`) with embedded raster extraction, page rendering, and dual-axis periodicity map candidate scoring.
- Added layout-aware room parsing (`room_parser.py`) supporting `PaddleOCRVL(pipeline_version="v1.8")` with `PP-DocLayoutV4`, `use_layout_deform=True` opt-in, and multi-column PyMuPDF fallback.
- Added map token scrubbing (`map_scrub.py`) with template/OCR localization, `facebook/sam2.1-hiera-large` segmentation, and `Big-LaMa` / texture-matched Telea inpainting.
- Added grid detection and vectorization (`wall_trace.py`) for square and faint hex grids, grid-line suppression, artistic hatch filtering, door portal detection, and Universal VTT `.dd2vtt` serialization.
- Added exporters (`exporters.py`) for `.dd2vtt`, Foundry VTT v11-v14 `module.json` + JSON packs + world importer zip, and Obsidian Markdown vaults.
- Added interactive HTML5 Canvas UI (`server.py` + `static/index.html`) with DM/Player split slider, drag-and-drop PDF loading, pin/wall/portal/eraser editing, interactive Scrub Brush + Undo Scrub (`POST /api/scrub` & `/api/scrub/undo`), inline Inspector pin/door linking controls, live room filter, half-grid snap, and cache-safe bundle downloads.
- Hardened server concurrency locking and `/api/state` validation, CLI/API bounds checking, single-page dungeon parsing, inline bold/period room headings, `S -> S1` secret marker linking, chromatic/dark-blueprint grid & doorway extraction, secret-portal solid wall splitting, 2K+ glyph scaling, cached single-pass SAM2 + ROI Big-LaMa inference, duplicate Obsidian room note deduplication, and Foundry v11-v14 schema hygiene.
