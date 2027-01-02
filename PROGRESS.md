# DelveForge Progress

## Current State

- Version: `1.3.0`.
- Verified working:
  - Python 3.12 editable install and clean wheel/sdist build.
  - Real RTX 4090 GPU end-to-end run on a 4-page scanned dungeon PDF (`PaddleOCR-VL-1.8`, `PP-DocLayoutV4` with `use_layout_deform=True`, `Sam2.1-hiera-large`, and `Big-LaMa` coexisting in one process via `nvidia-cudnn-cu12==9.10.2.21`).
  - Full `pytest` suite covering the 4-page worked example, pixel-variance scrub verification, `.dd2vtt` `line_of_sight` + `portals` + zero interior grid walls, Foundry zip `Note` pin `entryId` linkage, Obsidian Markdown vault, scanned image-only OCR routing, faint hex grid detection, artistic hatch suppression, CLI error handling, and FastAPI endpoints.
  - Live headless Chromium Playwright UI walkthrough and screenshot (`docs/workbench.png`) verifying DM/Player split slider, pin inspector, wall/door overlays, and exports.

## Final Review Findings

### What Was Checked and Fixed in Senior Review
1. `pdf_ingest._estimate_grid_signal`: prose pages originally triggered 1D Y autocorrelation; switched to geometric mean across X and Y thin-line comb responses and gated page-level size/ortho bonuses on actual non-blank structural edge density.
2. `wall_trace._fundamental_period`: fixed OpenCV `(1, 9)` vs `(9, 1)` Gaussian kernel orientation bug, masked out `>=3px` walls before computing grid line periodicity so `192px` room widths cannot mask `64px`/`72px` grids, and calibrated hex vs square orientation prominence (`0 deg` vs `+-30/60 deg`).
3. `map_scrub.inpaint_map`: added local surrounding-floor grain matching to the Telea fallback and added a direct `torch.jit.load` `big-lama.pt` fallback when `simple-lama-inpainting` is omitted due to its upstream `pillow<10` metadata constraint.
4. `wall_trace._trace_skeleton_polylines` and `exporters.build_foundry_data`: extracted shared `_walk_chain` and `_foundry_wall_doc` helpers to eliminate duplicate loops.
5. `server.py` and `static/index.html`: added `/api/download/obsidian` zip export, `Snap 1/2 Grid` toggle, expandable room key cards with table badges, and `DM MAP` / `PLAYER` split overlay pills.

6. Review-loop hardening pass:
   - `map_scrub.py`: scaled `_detect_bare_glyph_candidates` median kernel and bounds for 2K/4K battlemaps, added BGR conversion and cached `TextRecognition()` (`PP-OCRv6_medium_rec`) in `_verify_with_paddle_ocr`, eliminated false `(T)` detections on hatched border ticks, added `S -> S1` / zero-padded room linkage, and cached `Big-LaMa` inference on merged context-padded ROIs.
   - `wall_trace.py`: added TSR-blue/chromatic ink boost on parchment backgrounds and automatic dark-mode white-on-navy blueprint inversion detection without flooding floors.
   - `pipeline.py` & `room_parser.py`: fixed single-page dungeon skipping (`map_pages`), preserved `overview` + `ocr_engine` across `export_from_state`, extracted shared `.from_dict` deserializers onto `models.py`, and validated `--page >= 1`.
   - `exporters.py` & `server.py` & `static/index.html`: normalized unlinked Foundry Note `entryId` to `None`, moved legacy top-level grid keys to v11 compatibility path only, cleaned stale `candidates/` and `obsidian/Rooms/` files on reload, shipped live `Scrub Brush` (`POST /api/scrub` + `/api/scrub/undo`), drag-and-drop PDF dropzone, status preservation across view-locked reloads, and editable Inspector controls.
7. Second review-loop hardening pass:
   - `wall_trace.py`: extracted shared `_is_inverted_blueprint` predicate across `_thin_line_response`, `extract_wall_mask`, and `detect_portals` so dark-mode blueprint maps preserve floor grid spacing and doorway polarity; fixed `_gap_has_door_signal` open-archway threshold; added `split_walls_for_portals` so secret doors cut underlying solid walls for real LOS/movement clearance.
   - `map_scrub.py`: cached `Sam2Model`/`Sam2Processor` and switched `_Sam2Masker.segment_pins` to single-pass `get_image_embeddings` prompt decoding per map.
   - `room_parser.py`: added inline bold-span and period-delimited heading splitting (`_split_inline_heading`) across both PyMuPDF and PaddleOCR-VL paths, plus clean PDF metadata title fallback.
8. Third review-loop hardening pass:
   - `server.py` & `pipeline.py`: added workspace `threading.Lock` + non-blocking async `anyio.to_thread.run_sync` upload handling, strict `PUT /api/state` validation via `.from_dict`, `Cache-Control: no-store` on downloadable exports, `.scrub_undo` cleanup across candidate reprocessing, and explicit CLI/API parameter bounds checks.
   - `exporters.py`, `room_parser.py`, & `static/index.html`: deduplicated colliding Obsidian room note stems, filtered boilerplate generator PDF titles (`Microsoft Word`, `Homebrewery`, etc.), synced `Ctrl+Z` `undo()` with `hydrateControls()` + `updateInspector()`, locked `#candidateSelect` during busy requests, and added a live `Filter...` room search bar.
9. v1.1.0: added native PDF vector wall extraction, planar room polygonization, prose lights/locks/traps linking, and opt-in Foundry v14 live push.
10. v1.2.0 parity and workbench hardening pass:
    - `wall_trace.py` and `exporters.py`: exported extracted `RoomLight` sources into Universal VTT `.dd2vtt` `lights` (grid-unit positions, 5 ft/sq range) and enriched Obsidian room notes with adjacent-room `[[Rooms/<stem>|<heading>]]` wikilinks, lighting, locked entry DCs, and `> [!warning] Trap` callouts.
    - `pipeline.py` and `server.py`: fixed `export_from_state()` to always recompute room topology and rewrite `topology.json` plus `state["portals"]`, extracted shared `resolve_vector_geometry()` so `POST /api/retrace` preserves `wall_source="pdf_vector"` (with `use_vector_walls` opt-out), registered `GET /api/download/topology`, and staged `POST /api/upload` into a temp directory with backup rollback and path rebasing (including `ingest.pdf_path`).
    - `pdf_ingest.py`: dropped the chained PyMuPDF traceback reference in `open_pdf()` so Windows releases corrupt PDF file handles immediately before stage cleanup.
    - `static/index.html`: added `wall_source` and region/light counts in `#projectMeta`, `Vector Walls` toggle, `Regions & Lights` canvas overlay with `Path2D`-clipped light glows, `topology.json` download link, save-before-export guard, and collapsible `Foundry v14 Push` form (`dry_run` on by default).
11. v1.3.0 workbench redesign (`static/index.html`): applied Booyaka Design System v3 (Pure Paper / Crisp Obsidian + Signal Terracotta), Top Instrument Bar, inline telemetry ledger, `Topology & Exports` room polygon table, Environment Diagnostics drawer wired to `/api/health`, keyboard shortcuts popover, `booyaka:theme` persistence, `postMessage` sync, and `?embed=1` mode.

### What Did We Miss (Brief vs Build Line-by-Line)
- Single-PDF dungeon/location scope, `pyproject.toml`, `cli.py`, `pdf_ingest.py`, `room_parser.py`, `map_scrub.py`, `wall_trace.py`, `exporters.py`, `server.py`, `static/index.html`, `tests/test_pipeline.py`: all implemented and verified.
- Note on packaging: `simple-lama-inpainting==0.1.2` declares `pillow<10` and `numpy<2` in its PyPI metadata, which conflicts with `transformers` and `paddlex` during strict pip resolution. Kept it in `[project.optional-dependencies].lama` and implemented direct `big-lama.pt` TorchScript loading inside `map_scrub.py` so `pip install delveforge` resolves cleanly without `--no-deps`.
- Note on Foundry packs: Foundry v11-v14 natively loads LevelDB directories for declared compendiums, while the v1 brief outputs `packs/scenes.json` and `packs/journals.json` paired with `scripts/delveforge-import.mjs` (`keepId: true` world importer) so the module imports cleanly across v11-v14 without native C++ `plyvel` build dependencies on Windows.

## Concrete Next Steps (v2)

1. Double-page spread gutter stitching (joining maps split across facing PDF pages, inspired by Bindery's seam stitcher).
2. Multi-map per-PDF workspace tabs so large dungeon modules with 4-10 levels export as one multi-scene Foundry module and linked Obsidian vault.
3. Optional LevelDB compendium pack builder via Node/classic-level subprocess when Foundry CLI or Node is present on the host.
4. System-specific statblock-to-Actor JSON mappers (D&D 5e and PF2e) alongside generic Markdown/Journal tables.
