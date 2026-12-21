"""Command-line interface for DelveForge (`delveforge build` and `delveforge serve`)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__
from .foundry_live import FoundryPushConfig
from .models import DelveForgeError
from .pipeline import run_build


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="delveforge",
        description="Convert RPG adventure PDFs into spoiler-free player maps, UVTT walls, Foundry VTT modules, and Obsidian vaults.",
    )
    parser.add_argument("--version", action="version", version=f"delveforge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Process an adventure PDF and export all VTT/Obsidian artifacts.")
    p_build.add_argument("pdf", help="Path to the input RPG adventure PDF.")
    p_build.add_argument("--out", "-o", required=True, help="Output directory for generated artifacts.")
    p_build.add_argument("--page", type=int, default=None, help="1-based PDF page number to prioritize for map selection.")
    p_build.add_argument("--candidate", default=None, help="Explicit map candidate ID (e.g., p1_emb1).")
    p_build.add_argument("--dpi", type=int, default=150, help="Page render DPI for layout/page fallback (default: 150).")
    p_build.add_argument("--grid-size", type=int, default=None, help="Override detected grid size in pixels per square.")
    p_build.add_argument("--wall-thresh", type=int, default=95, help="Grayscale wall darkness threshold 0..255 (default: 95).")
    p_build.add_argument("--wall-thickness", type=int, default=3, help="Minimum wall stroke thickness in pixels (default: 3).")
    p_build.add_argument("--no-hatch-filter", action="store_true", help="Disable artistic hatch border filtering.")
    p_build.add_argument("--use-layout-deform", action="store_true", help="Enable PP-DocLayoutV4 geometric deformation correction.")
    p_build.add_argument(
        "--ocr-mode",
        choices=("auto", "paddle", "pymupdf"),
        default="auto",
        help="Text extraction backend: auto (PyMuPDF + PaddleOCR on scans), paddle, or pymupdf.",
    )
    p_build.add_argument("--use-map-ocr", action="store_true", help="Run PaddleOCR verification on map label crops.")
    p_build.add_argument("--no-ai", action="store_true", help="Disable neural weights (SAM2/LaMa/PaddleOCR) and use fast CPU heuristics.")
    p_build.add_argument("--no-vector-walls", action="store_true", help="Disable native PDF vector wall extraction and force raster wall tracing.")
    p_build.add_argument("--dilate", type=int, default=4, help="Inpainting mask dilation radius in pixels (default: 4).")
    p_build.add_argument("--foundry-url", default=None, help="Opt-in Foundry VTT v14 live push base URL (e.g. http://127.0.0.1:30000).")
    p_build.add_argument("--foundry-token", default="", help="Optional API key/token for Foundry v14 live push.")
    p_build.add_argument("--foundry-world", default="", help="Optional Foundry world ID for live push.")
    p_build.add_argument("--foundry-dry-run", action="store_true", help="Validate Foundry v14 push payload without sending HTTP requests.")
    p_build.add_argument("--json", action="store_true", help="Print build result summary as JSON.")

    p_serve = sub.add_parser("serve", help="Start the local DelveForge interactive Canvas workbench UI.")
    p_serve.add_argument("--pdf", default=None, help="Optional PDF to pre-load on startup.")
    p_serve.add_argument("--out", "-o", default="./delveforge_out", help="Workspace directory for loaded PDF and exports.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser.")
    p_serve.add_argument("--no-ai", action="store_true", help="Run workbench in lightweight heuristic mode without GPU weights.")
    return parser


def _cmd_build(args: argparse.Namespace) -> int:
    foundry_cfg = (
        FoundryPushConfig(
            base_url=args.foundry_url,
            api_key=args.foundry_token,
            world_id=args.foundry_world,
            dry_run=args.foundry_dry_run,
        )
        if args.foundry_url
        else None
    )
    state = run_build(
        args.pdf,
        args.out,
        page=args.page,
        candidate_id=args.candidate,
        dpi=args.dpi,
        grid_size=args.grid_size,
        wall_threshold=args.wall_thresh,
        wall_min_thickness=args.wall_thickness,
        hatch_suppression=not args.no_hatch_filter,
        use_layout_deform=args.use_layout_deform,
        ocr_mode=args.ocr_mode,
        use_ai=not args.no_ai,
        use_map_ocr=args.use_map_ocr,
        dilate_px=args.dilate,
        use_vector_walls=not args.no_vector_walls,
        foundry_push=foundry_cfg,
    )
    if args.json:
        summary = {
            "title": state["title"],
            "selected_candidate": state["selected_candidate"],
            "ocr_engine": state["ocr_engine"],
            "inpaint_method": state["inpaint_method"],
            "wall_source": state.get("wall_source", "raster"),
            "rooms": len(state["rooms"]),
            "room_polygons": len(state.get("room_polygons", [])),
            "pins": len(state["pins"]),
            "walls": len(state["walls"]),
            "portals": len(state["portals"]),
            "pixels_per_grid": state["grid"]["pixels_per_grid"],
            "grid_type": state["grid"]["grid_type"],
            "foundry_push": state.get("foundry_push"),
            "outputs": {
                "player_map": state["player_map"],
                "pins": str(Path(args.out) / "pins.json"),
                "topology": state.get("topology_json", str(Path(args.out) / "topology.json")),
                "map_dd2vtt": state["map_dd2vtt"],
                "foundry_module": state["foundry_module"],
                "obsidian_vault": state["obsidian_vault"],
            },
        }
        print(json.dumps(summary, indent=2))
    else:
        print(f"DelveForge built: {state['title']}")
        print(f"  Map candidate : {state['selected_candidate']} ({state['width']}x{state['height']} px)")
        print(f"  Grid detected : {state['grid']['grid_type']} @ {state['grid']['pixels_per_grid']} px/grid")
        print(f"  Wall source   : {state.get('wall_source', 'raster')}")
        print(f"  OCR / Inpaint : {state['ocr_engine']} / {state['inpaint_method']}")
        print(
            f"  Parsed        : {len(state['rooms'])} rooms, {len(state.get('room_polygons', []))} polygons, "
            f"{len(state['pins'])} pins, {len(state['walls'])} walls, {len(state['portals'])} portals"
        )
        print(f"  Player map    : {state['player_map']}")
        print(f"  UVTT map      : {state['map_dd2vtt']}")
        print(f"  Foundry module: {state['foundry_module']}")
        print(f"  Obsidian vault: {state['obsidian_vault']}")
        if state.get("foundry_push"):
            fp = state["foundry_push"]
            mode = "dry-run" if fp.get("dry_run") else "pushed"
            print(f"  Foundry v14   : {mode} to {fp.get('base_url')} (scene={fp.get('scene_id')})")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    if args.pdf and not Path(args.pdf).exists():
        raise DelveForgeError(f"PDF file not found: {args.pdf}")

    app = create_app(args.out, initial_pdf=args.pdf, use_ai=not args.no_ai)
    url = f"http://{args.host}:{args.port}"
    print(f"DelveForge workbench running at {url}")
    if not args.no_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    run_kwargs: dict[str, object] = {"host": args.host, "port": args.port, "log_level": "info"}
    if sys.platform == "win32":
        # SelectorEventLoop avoids harmless WinError 10054 noise when browsers cancel requests
        run_kwargs["loop"] = "asyncio:SelectorEventLoop"
    try:
        uvicorn.run(app, **run_kwargs)  # type: ignore[arg-type]
    except Exception:
        run_kwargs.pop("loop", None)
        uvicorn.run(app, **run_kwargs)  # type: ignore[arg-type]
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `delveforge`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return _cmd_build(args)
        if args.command == "serve":
            return _cmd_serve(args)
        parser.print_help()
        return 2
    except DelveForgeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"System error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
