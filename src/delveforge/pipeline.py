"""End-to-end adventure conversion pipeline and editable project state persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .exporters import export_dd2vtt, export_foundry_module, export_obsidian_vault
from .foundry_live import FoundryPushConfig, TransportFn, push_to_foundry_v14
from .map_scrub import scrub_map
from .models import (
    AdventureData,
    DelveForgeError,
    DocBlock,
    GridInfo,
    MapCandidate,
    MapPin,
    Portal,
    RoomEntry,
    VectorGeometry,
    WallSegment,
)
from .pdf_ingest import extract_pdf_map_labels, extract_pdf_vector_geometry, ingest_pdf
from .room_parser import parse_rooms
from .topology import build_room_topology
from .wall_trace import trace_walls_and_portals


def resolve_vector_geometry(
    pdf_path: str | Path | None,
    page_index: int | None,
    map_width: int,
    map_height: int,
    *,
    bbox_pdf: tuple[float, float, float, float] | None = None,
    min_wall_thickness: int = 3,
    use_vector_walls: bool = True,
) -> tuple[VectorGeometry | None, str]:
    """Extract PDF vector walls when enabled and available, returning (geometry, wall_source)."""
    if not use_vector_walls or pdf_path is None or page_index is None:
        return None, "raster"
    path = Path(pdf_path)
    if not path.exists():
        return None, "raster"
    vector_geom = extract_pdf_vector_geometry(
        path,
        page_index,
        map_width,
        map_height,
        bbox_pdf=bbox_pdf,
        min_wall_thickness_px=float(min_wall_thickness),
    )
    wall_source = "pdf_vector" if vector_geom.has_vector_walls else "raster"
    return vector_geom, wall_source


def run_build(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    page: int | None = None,
    candidate_id: str | None = None,
    dpi: int = 150,
    grid_size: int | None = None,
    wall_threshold: int = 95,
    wall_min_thickness: int = 3,
    hatch_suppression: bool = True,
    use_layout_deform: bool = False,
    ocr_mode: str = "auto",
    use_ai: bool = True,
    use_map_ocr: bool = False,
    dilate_px: int = 4,
    erase_rects: list[tuple[int, int, int, int]] | None = None,
    use_vector_walls: bool = True,
    foundry_push: FoundryPushConfig | None = None,
    foundry_transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Run the full PDF -> Player Map, UVTT, Foundry Module, and Obsidian Vault pipeline."""
    if not (36 <= dpi <= 600):
        raise DelveForgeError("--dpi must be between 36 and 600.")
    if not (0 <= wall_threshold <= 255):
        raise DelveForgeError("--wall-thresh must be between 0 and 255.")
    if not (1 <= wall_min_thickness <= 40):
        raise DelveForgeError("--wall-thickness must be between 1 and 40.")
    if not (0 <= dilate_px <= 48):
        raise DelveForgeError("--dilate must be between 0 and 48.")
    if grid_size is not None and not (8 <= grid_size <= 1024):
        raise DelveForgeError("--grid-size must be between 8 and 1024.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    candidates, ingest_summary = ingest_pdf(pdf_path, out, dpi=dpi)
    if not candidates:
        raise DelveForgeError("No viable map candidates found in the PDF.")

    selected: MapCandidate | None = None
    if candidate_id:
        for c in candidates:
            if c.candidate_id == candidate_id:
                selected = c
                break
        if selected is None:
            raise DelveForgeError(f"Map candidate '{candidate_id}' not found.")
    elif page is not None:
        if page < 1:
            raise DelveForgeError("--page must be >= 1 (1-based PDF page number).")
        page_cands = [c for c in candidates if c.page_index == (page - 1)]
        if not page_cands:
            raise DelveForgeError(f"No map candidates found on page {page}.")
        selected = page_cands[0]
    else:
        selected = candidates[0]

    # Exclude multi-page pure map pages from room prose parsing, but always parse single-page dungeons
    map_pages = {selected.page_index} if ingest_summary.get("page_count", 1) > 1 else set()
    effective_ocr_mode = ocr_mode if use_ai else "pymupdf"
    adventure = parse_rooms(
        pdf_path,
        map_pages=map_pages,
        ocr_mode=effective_ocr_mode,
        use_layout_deform=use_layout_deform,
        dpi=dpi,
    )

    dm_rgb = np.asarray(Image.open(selected.image_path).convert("RGB"), dtype=np.uint8)
    dm_path = out / "dm_map.png"
    Image.fromarray(dm_rgb).save(dm_path)

    pdf_label_cands = extract_pdf_map_labels(
        pdf_path,
        selected.page_index,
        int(dm_rgb.shape[1]),
        int(dm_rgb.shape[0]),
        bbox_pdf=selected.bbox_pdf,
    )

    player_rgb, pins, _, inpaint_method = scrub_map(
        dm_rgb,
        rooms=adventure.rooms,
        use_ocr=use_map_ocr,
        use_sam2=use_ai,
        use_lama=use_ai,
        dilate_px=dilate_px,
        extra_candidates=pdf_label_cands,
    )
    player_path = out / "player_map.png"
    Image.fromarray(player_rgb).save(player_path)

    vector_geom, wall_source = resolve_vector_geometry(
        pdf_path,
        selected.page_index,
        int(player_rgb.shape[1]),
        int(player_rgb.shape[0]),
        bbox_pdf=selected.bbox_pdf,
        min_wall_thickness=wall_min_thickness,
        use_vector_walls=use_vector_walls,
    )

    walls, portals, grid_info, _ = trace_walls_and_portals(
        player_rgb,
        pins=pins,
        override_pixels_per_grid=grid_size,
        wall_threshold=wall_threshold,
        wall_min_thickness=wall_min_thickness,
        hatch_suppression=hatch_suppression,
        erase_rects=erase_rects,
        vector_geometry=vector_geom,
    )

    room_polygons = build_room_topology(
        walls,
        portals,
        adventure.rooms,
        pins,
        pixels_per_grid=grid_info.pixels_per_grid,
        map_size=(int(player_rgb.shape[1]), int(player_rgb.shape[0])),
    )

    dd2vtt_path = export_dd2vtt(
        out / "map.dd2vtt",
        player_rgb,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    foundry_path = export_foundry_module(
        out / "foundry_module.zip",
        adventure.title,
        player_rgb,
        dm_rgb,
        adventure.rooms,
        pins,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    obsidian_path = export_obsidian_vault(
        out / "obsidian",
        adventure.title,
        player_rgb,
        dm_rgb,
        adventure,
        pins,
        room_polygons=room_polygons,
    )

    pins_path = out / "pins.json"
    pins_path.write_text(json.dumps([p.to_dict() for p in pins], indent=2), encoding="utf-8")

    rooms_path = out / "rooms.json"
    rooms_path.write_text(json.dumps(adventure.to_dict(), indent=2), encoding="utf-8")

    topology_path = out / "topology.json"
    topology_path.write_text(
        json.dumps([rp.to_dict() for rp in room_polygons], indent=2), encoding="utf-8"
    )

    foundry_push_summary: dict[str, Any] | None = None
    if foundry_push is not None:
        push_result = push_to_foundry_v14(
            foundry_push,
            adventure.title,
            player_rgb,
            adventure.rooms,
            pins,
            walls,
            portals,
            grid_info,
            room_polygons=room_polygons,
            transport=foundry_transport,
        )
        foundry_push_summary = push_result.to_dict()

    state = {
        "title": adventure.title,
        "pdf_path": str(Path(pdf_path).resolve()),
        "selected_candidate": selected.candidate_id,
        "candidates": [c.to_dict() for c in candidates],
        "ingest": ingest_summary,
        "inpaint_method": inpaint_method,
        "ocr_engine": adventure.ocr_engine,
        "wall_source": wall_source,
        "dm_map": str(dm_path),
        "player_map": str(player_path),
        "map_dd2vtt": str(dd2vtt_path),
        "foundry_module": str(foundry_path),
        "obsidian_vault": str(obsidian_path),
        "topology_json": str(topology_path),
        "grid": grid_info.to_dict(),
        "width": int(player_rgb.shape[1]),
        "height": int(player_rgb.shape[0]),
        "pins": [p.to_dict() for p in pins],
        "walls": [w.to_dict() for w in walls],
        "portals": [p.to_dict() for p in portals],
        "rooms": [r.to_dict() for r in adventure.rooms],
        "room_polygons": [rp.to_dict() for rp in room_polygons],
        "overview": [b.to_dict() for b in adventure.overview],
        "foundry_push": foundry_push_summary,
        "params": {
            "wall_threshold": wall_threshold,
            "wall_min_thickness": wall_min_thickness,
            "hatch_suppression": hatch_suppression,
            "pixels_per_grid": grid_info.pixels_per_grid,
            "use_layout_deform": use_layout_deform,
            "use_vector_walls": use_vector_walls,
            "erase_rects": [list(r) for r in (erase_rects or [])],
        },
    }
    (out / "project_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def export_from_state(out_dir: str | Path, state: dict[str, Any]) -> dict[str, str]:
    """Re-export map.dd2vtt, foundry_module.zip, obsidian/, and pins.json from edited UI state."""
    out = Path(out_dir)
    player_rgb = np.asarray(Image.open(out / "player_map.png").convert("RGB"), dtype=np.uint8)
    dm_rgb = np.asarray(Image.open(out / "dm_map.png").convert("RGB"), dtype=np.uint8)

    grid_info = GridInfo.from_dict(state.get("grid", {}))
    rooms = [RoomEntry.from_dict(r) for r in state.get("rooms", [])]
    pins = [MapPin.from_dict(p) for p in state.get("pins", [])]
    walls = [WallSegment.from_dict(w) for w in state.get("walls", [])]
    portals = [Portal.from_dict(p) for p in state.get("portals", [])]
    room_polygons = build_room_topology(
        walls,
        portals,
        rooms,
        pins,
        pixels_per_grid=grid_info.pixels_per_grid,
        map_size=(int(player_rgb.shape[1]), int(player_rgb.shape[0])),
    )
    overview = [DocBlock.from_dict(b) for b in state.get("overview", [])]
    adventure = AdventureData(
        title=state.get("title", "Adventure"),
        overview=overview,
        rooms=rooms,
        ocr_engine=state.get("ocr_engine", "pymupdf"),
    )

    dd2vtt_path = export_dd2vtt(
        out / "map.dd2vtt",
        player_rgb,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    foundry_path = export_foundry_module(
        out / "foundry_module.zip",
        adventure.title,
        player_rgb,
        dm_rgb,
        rooms,
        pins,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    obsidian_path = export_obsidian_vault(
        out / "obsidian",
        adventure.title,
        player_rgb,
        dm_rgb,
        adventure,
        pins,
        room_polygons=room_polygons,
    )
    pins_path = out / "pins.json"
    pins_path.write_text(json.dumps([p.to_dict() for p in pins], indent=2), encoding="utf-8")
    topology_path = out / "topology.json"
    topology_path.write_text(
        json.dumps([rp.to_dict() for rp in room_polygons], indent=2), encoding="utf-8"
    )
    state["pins"] = [p.to_dict() for p in pins]
    state["rooms"] = [r.to_dict() for r in rooms]
    state["portals"] = [p.to_dict() for p in portals]
    state["room_polygons"] = [rp.to_dict() for rp in room_polygons]
    state["topology_json"] = str(topology_path)
    (out / "project_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {
        "map_dd2vtt": str(dd2vtt_path),
        "foundry_module": str(foundry_path),
        "obsidian_vault": str(obsidian_path),
        "pins": str(pins_path),
        "topology_json": str(topology_path),
    }
