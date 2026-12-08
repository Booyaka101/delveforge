# Changelog

## 1.0.0 - 2026-12-08

- Initial release of DelveForge (`delveforge`) CLI and local FastAPI Canvas workbench.
- Added PDF ingestion (`pdf_ingest.py`) with embedded raster extraction, page rendering, and dual-axis periodicity map candidate scoring.
- Added layout-aware room parsing (`room_parser.py`) supporting `PaddleOCRVL(pipeline_version="v1.8")` with `PP-DocLayoutV4`, `use_layout_deform=True` opt-in, and multi-column PyMuPDF fallback.
- Added map token scrubbing (`map_scrub.py`) with template/OCR localization, `facebook/sam2.1-hiera-large` segmentation, and `Big-LaMa` / texture-matched Telea inpainting.
- Added grid detection and vectorization (`wall_trace.py`) for square and faint hex grids, grid-line suppression, artistic hatch filtering, door portal detection, and Universal VTT `.dd2vtt` serialization.
- Added exporters (`exporters.py`) for `.dd2vtt`, Foundry VTT v11-v14 `module.json` + JSON packs + world importer zip, and Obsidian Markdown vaults.
- Added interactive HTML5 Canvas UI (`server.py` + `static/index.html`) with DM/Player split slider, drag-and-drop PDF loading, pin/wall/portal/eraser editing, interactive Scrub Brush + Undo Scrub (`POST /api/scrub` & `/api/scrub/undo`), inline Inspector pin/door linking controls, live room filter, half-grid snap, and cache-safe bundle downloads.
- Hardened server concurrency locking and `/api/state` validation, CLI/API bounds checking, single-page dungeon parsing, inline bold/period room headings, `S -> S1` secret marker linking, chromatic/dark-blueprint grid & doorway extraction, secret-portal solid wall splitting, 2K+ glyph scaling, cached single-pass SAM2 + ROI Big-LaMa inference, duplicate Obsidian room note deduplication, and Foundry v11-v14 schema hygiene.
