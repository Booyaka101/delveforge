"""Unit and integration tests for native PDF vector extraction, planar room topology, and Foundry v14 live push."""

from __future__ import annotations

import builtins
import json
import math
import socket
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from delveforge.cli import main as cli_main
from delveforge.exporters import build_foundry_data, export_dd2vtt, export_obsidian_vault
from delveforge.foundry_live import FoundryPushConfig, push_to_foundry_v14
from delveforge.models import (
    AdventureData,
    DelveForgeError,
    GridInfo,
    MapPin,
    Portal,
    RoomEntry,
    RoomLight,
    RoomPolygon,
    RoomTrap,
    WallSegment,
)
from delveforge.pdf_ingest import extract_pdf_vector_geometry
from delveforge.pipeline import export_from_state, run_build
from delveforge.server import create_app
from delveforge.topology import (
    _point_in_polygon,
    build_room_topology,
    extract_prose_features,
    polygonize_walls,
)
from delveforge.wall_trace import build_dd2vtt_payload, detect_vector_grid, trace_walls_and_portals


def build_vector_dungeon_pdf(out_pdf: Path, *, dark_blueprint: bool = False) -> Path:
    """Create a 2-page digital vector dungeon PDF with vector walls, grid hairlines, doors, and room prose."""
    doc = fitz.open()

    # Page 1: 480x480 pt vector dungeon map (rendered at 150 DPI -> 1000x1000 px, scale = 150/72)
    pg = doc.new_page(width=480, height=480)
    shape = pg.new_shape()

    if dark_blueprint:
        shape.draw_rect(fitz.Rect(0, 0, 480, 480))
        shape.finish(fill=(0.08, 0.12, 0.18), color=None)
        grid_col = (0.28, 0.36, 0.46)
        wall_col = (0.94, 0.96, 0.99)
        door_col = (0.85, 0.55, 0.22)
        text_col = (0.94, 0.96, 0.99)
    else:
        shape.draw_rect(fitz.Rect(0, 0, 480, 480))
        shape.finish(fill=(0.94, 0.93, 0.89), color=None)
        grid_col = (0.72, 0.72, 0.70)
        wall_col = (0.08, 0.08, 0.08)
        door_col = (0.52, 0.26, 0.10)
        text_col = (0.08, 0.08, 0.08)

    # Thin 0.5pt square grid hairlines every 30 pt (~62.5 px at 150 DPI)
    for pos in range(30, 480, 30):
        shape.draw_line(fitz.Point(pos, 0), fitz.Point(pos, 480))
        shape.finish(color=grid_col, width=0.5, closePath=False)
        shape.draw_line(fitz.Point(0, pos), fitz.Point(480, pos))
        shape.finish(color=grid_col, width=0.5, closePath=False)

    # Thick 3.5pt (~7.3 px) outer dungeon walls: (60, 60) .. (420, 420)
    # Split the top wall into two collinear segments to test collinear merging!
    wall_segments = [
        ((60, 60), (240, 60)),
        ((240, 60), (420, 60)),
        ((420, 60), (420, 420)),
        ((420, 420), (60, 420)),
        ((60, 420), (60, 60)),
        # Vertical divider at x=240 with 30pt doorway gap y=150..180
        ((240, 60), (240, 150)),
        ((240, 180), (240, 420)),
        # Horizontal divider in right half at y=240 with 30pt doorway gap x=315..345
        ((240, 240), (315, 240)),
        ((345, 240), (420, 240)),
    ]
    for p0, p1 in wall_segments:
        shape.draw_line(fitz.Point(*p0), fitz.Point(*p1))
        shape.finish(color=wall_col, width=3.5, closePath=False)

    # Vector door leaf bar across vertical doorway (240, 152..178)
    shape.draw_rect(fitz.Rect(238.5, 152, 241.5, 178))
    shape.finish(fill=door_col, color=None)

    # Vector door leaf + Bezier swing arc across horizontal doorway (317..343, 240)
    shape.draw_line(fitz.Point(317, 240), fitz.Point(343, 240))
    shape.finish(color=door_col, width=1.6, closePath=False)
    shape.draw_bezier(
        fitz.Point(317, 240),
        fitz.Point(317, 218),
        fitz.Point(334, 214),
        fitz.Point(343, 240),
    )
    shape.finish(color=door_col, width=0.9, closePath=False)

    shape.commit()

    # Room number labels inside each room (1=left, 2=top-right, 3=bottom-right)
    pg.insert_text((145, 245), "1", fontsize=18, fontname="hebo", color=text_col)
    pg.insert_text((325, 155), "2", fontsize=18, fontname="hebo", color=text_col)
    pg.insert_text((325, 335), "3", fontsize=18, fontname="hebo", color=text_col)

    # Page 2: Rich room key prose with lights, locked doors, and traps
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((48, 60), "Vector Sanctum", fontsize=18, fontname="hebo")
    p2.insert_text((48, 100), "1. Torchlit Nave", fontsize=13, fontname="hebo")
    p2.insert_textbox(
        fitz.Rect(48, 114, 540, 190),
        "Flickering torches line the damp limestone pillars. The eastern oak door is locked (DC 15).",
        fontsize=10,
        fontname="helv",
    )
    p2.insert_text((48, 210), "2. Guarded Reliquary", fontsize=13, fontname="hebo")
    p2.insert_textbox(
        fitz.Rect(48, 224, 540, 300),
        "A glowing crystal brazier bathes the stone lectern in pale fire. A hidden pit trap (DC 14, 2d6 piercing damage) sits before the southern arch.",
        fontsize=10,
        fontname="helv",
    )
    p2.insert_text((48, 320), "3. Bone Vault", fontsize=13, fontname="hebo")
    p2.insert_textbox(
        fitz.Rect(48, 334, 540, 410),
        "Dusty ossuary shelves hold tarnished silver chalices behind iron bars.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(str(out_pdf))
    doc.close()
    return out_pdf


def test_native_pdf_vector_extraction_and_grid_filtering(tmp_path: Path) -> None:
    """Verify PyMuPDF get_drawings() extracts walls, filters grid hairlines, merges collinear segments, and detects doors."""
    pdf_path = build_vector_dungeon_pdf(tmp_path / "vector_dungeon.pdf")
    geom = extract_pdf_vector_geometry(pdf_path, page_index=0, map_width=1000, map_height=1000)

    assert geom.has_vector_walls
    assert len(geom.grid_lines_x) >= 10
    assert len(geom.grid_lines_y) >= 10
    assert len(geom.door_segments) >= 2

    # Grid detector derives exact square grid spacing (~62-63 px for 30pt @ 1000/480 scale)
    vgrid = detect_vector_grid(geom.grid_lines_x, geom.grid_lines_y)
    assert vgrid is not None
    assert vgrid.grid_type == "square"
    assert abs(vgrid.pixels_per_grid - 62) <= 2

    # Top wall (60..240 + 240..420 -> 125..875 px at y=125) merged into a single collinear segment!
    top_walls = [w for w in geom.wall_segments if abs(w.y0 - 125.0) <= 3.0 and abs(w.y1 - 125.0) <= 3.0]
    assert len(top_walls) == 1
    assert abs((max(top_walls[0].x0, top_walls[0].x1) - min(top_walls[0].x0, top_walls[0].x1)) - 750.0) <= 4.0

    # Zero thin grid hairlines leaked into interior Room 1 floor (x in [160..460], y in [160..840])
    for seg in geom.wall_segments:
        mx = 0.5 * (seg.x0 + seg.x1)
        my = 0.5 * (seg.y0 + seg.y1)
        assert not (160 < mx < 460 and 160 < my < 840), f"Grid hairline leaked as wall: {seg}"

    # Verify dark-blueprint vector PDF extracts white structural walls cleanly too
    bp_pdf = build_vector_dungeon_pdf(tmp_path / "vector_bp.pdf", dark_blueprint=True)
    bp_geom = extract_pdf_vector_geometry(bp_pdf, page_index=0, map_width=1000, map_height=1000)
    assert bp_geom.has_vector_walls
    assert len(bp_geom.wall_segments) >= 6


def test_filled_bar_vector_walls_and_raster_fallback(tmp_path: Path) -> None:
    """Verify filled-bar PDF walls collapse to centerlines and raster-only PDFs fall back cleanly."""
    bar_pdf = tmp_path / "bars.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=400, height=400)
    s = pg.new_shape()
    # Four dark filled 6pt wall bars forming a square room
    for rect in (
        fitz.Rect(50, 50, 350, 56),
        fitz.Rect(50, 344, 350, 350),
        fitz.Rect(50, 50, 56, 350),
        fitz.Rect(344, 50, 350, 350),
    ):
        s.draw_rect(rect)
        s.finish(fill=(0.1, 0.1, 0.1), color=None)
    s.commit()
    doc.save(str(bar_pdf))
    doc.close()

    geom = extract_pdf_vector_geometry(bar_pdf, page_index=0, map_width=800, map_height=800)
    assert geom.has_vector_walls
    assert len(geom.wall_segments) == 4

    # Empty / scanned raster page has zero vector walls and falls back seamlessly to raster tracing
    blank_pdf = tmp_path / "scan_only.pdf"
    doc2 = fitz.open()
    doc2.new_page(width=400, height=400)
    doc2.save(str(blank_pdf))
    doc2.close()

    empty_geom = extract_pdf_vector_geometry(blank_pdf, page_index=0, map_width=640, map_height=640)
    assert not empty_geom.has_vector_walls

    # Raster fallback produces walls on a synthetic RGB image even when passed empty VectorGeometry
    img = np.full((512, 512, 3), 235, dtype=np.uint8)
    img[64:72, 64:448] = 20
    img[440:448, 64:448] = 20
    img[64:448, 64:72] = 20
    img[64:448, 440:448] = 20
    walls, _, _, _ = trace_walls_and_portals(img, vector_geometry=empty_geom)
    assert len(walls) >= 4


def test_planar_polygonize_shapely_and_pure_fallback_and_prose_linking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both shapely and pure-geometry backends polygonize rooms (including L-shapes) and link prose features."""
    # Construct a 3-room layout:
    # Room 1 (left rectangle: x=100..400, y=100..500)
    # Room 2 (top-right rectangle: x=400..700, y=100..300)
    # Room 3 (L-shaped bottom-right: x=400..700, y=300..500 minus corner notch x=550..700, y=400..500)
    walls = [
        WallSegment("w1", 100, 100, 700, 100),
        WallSegment("w2", 700, 100, 700, 400),
        WallSegment("w3", 700, 400, 550, 400),
        WallSegment("w4", 550, 400, 550, 500),
        WallSegment("w5", 550, 500, 100, 500),
        WallSegment("w6", 100, 500, 100, 100),
        # Divider x=400 with doorway gap y=180..230
        WallSegment("w7", 400, 100, 400, 180),
        WallSegment("w8", 400, 230, 400, 500),
        # Divider y=300 with doorway gap x=520..580
        WallSegment("w9", 400, 300, 520, 300),
        WallSegment("w10", 580, 300, 700, 300),
    ]
    portals = [
        Portal("p1", 400, 180, 400, 230, closed=True),
        Portal("p2", 520, 300, 580, 300, closed=True),
    ]

    polys_shapely = polygonize_walls(walls, portals, map_size=(800, 600), backend="shapely")
    polys_pure = polygonize_walls(walls, portals, map_size=(800, 600), backend="pure")

    assert len(polys_shapely) == 3
    assert len(polys_pure) == 3
    assert sorted(round(p.area_px) for p in polys_shapely) == sorted(round(p.area_px) for p in polys_pure)

    # Every interior representative point lies strictly inside its polygon (even the concave L-shape)
    for poly in polys_shapely + polys_pure:
        assert _point_in_polygon(poly.centroid[0], poly.centroid[1], poly.vertices)

    # Verify auto backend falls back cleanly to pure-geometry when shapely import fails
    real_import = builtins.__import__

    def _block_shapely(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("shapely"):
            raise ImportError("simulated missing shapely")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_shapely)
    polys_auto_fallback = polygonize_walls(walls, portals, map_size=(800, 600), backend="auto")
    monkeypatch.undo()
    assert len(polys_auto_fallback) == 3

    # Verify spatial linking of pins, adjacency, locks, lights, and traps
    rooms = [
        RoomEntry(
            room_id="1",
            heading="1. Entry Hall",
            title="Entry Hall",
            body=["Iron torches flicker along the masonry. The eastern oak door is locked (DC 15)."],
        ),
        RoomEntry(
            room_id="2",
            heading="2. Trap Chamber",
            title="Trap Chamber",
            body=["A glowing rune illuminates a pressure plate (DC 13, 1d10 poison damage) near the center."],
        ),
        RoomEntry(
            room_id="3",
            heading="3. L-Shaped Vault",
            title="L-Shaped Vault",
            body=["Quiet stone alcoves."],
        ),
    ]
    pins = [
        MapPin("pin_1", "1", "1", "room", 250, 300, (240, 290, 260, 310)),
        MapPin("pin_2", "2", "2", "room", 550, 200, (540, 190, 560, 210)),
        MapPin("pin_3", "3", "3", "room", 470, 400, (460, 390, 480, 410)),
        MapPin("pin_4", "T", "T", "trap", 610, 210, (600, 200, 620, 220)),
    ]

    linked = build_room_topology(walls, portals, rooms, pins, pixels_per_grid=64, map_size=(800, 600))
    by_rid = {p.room_id: p for p in linked}
    assert set(by_rid.keys()) == {"1", "2", "3"}

    # Adjacency: Room 1 <-> Room 2 <-> Room 3
    assert "2" in by_rid["1"].adjacent_room_ids
    assert {"1", "3"} <= set(by_rid["2"].adjacent_room_ids)
    assert "2" in by_rid["3"].adjacent_room_ids

    # Lock propagated onto eastern portal p1
    assert by_rid["1"].locked is True
    assert by_rid["1"].lock_dc == 15
    assert portals[0].locked is True
    assert portals[1].locked is False

    # Lights spatially inside enclosing room polygons
    assert len(by_rid["1"].lights) == 1
    assert _point_in_polygon(by_rid["1"].lights[0].x, by_rid["1"].lights[0].y, by_rid["1"].vertices)
    assert len(by_rid["2"].lights) == 1

    # Trap spatially bound to T pin inside Room 2
    assert len(by_rid["2"].traps) == 1
    assert by_rid["2"].traps[0].dc == 13
    assert "1d10" in by_rid["2"].traps[0].damage
    assert math.hypot(by_rid["2"].traps[0].x - 610, by_rid["2"].traps[0].y - 210) < 1.0

    # Foundry export reflects locked door ds=2, AmbientLights, and Scene Regions
    img = np.full((600, 800, 3), 230, dtype=np.uint8)
    _, _, scenes = build_foundry_data(
        "Topology Test",
        img,
        rooms,
        pins,
        walls,
        portals,
        GridInfo(pixels_per_grid=64),
        room_polygons=linked,
    )
    sc = scenes[0]
    assert len(sc["regions"]) == 3
    assert len(sc["lights"]) == 2
    locked_doors = [w for w in sc["walls"] if w["door"] == 1 and w["ds"] == 2]
    assert len(locked_doors) == 1


def test_prose_feature_extraction_edge_cases() -> None:
    """Verify prose extractor ignores non-door locks and extracts multiple features cleanly."""
    r = RoomEntry(
        room_id="9",
        heading="9. Armory",
        title="Armory",
        read_aloud=["Two bronze braziers cast warm light across rusted halberds."],
        body=["A locked chest sits in the corner. A hidden scythe trap (DC 16, 3d6 slashing damage) guards the dais."],
    )
    feats = extract_prose_features(r)
    # "locked chest" does not refer to a door/gate/portal so door-lock stays False
    assert feats["locked"] is False
    assert len(feats["lights"]) == 1 and feats["lights"][0]["animation_type"] == "flame"
    assert len(feats["traps"]) == 1 and feats["traps"][0]["dc"] == 16


def test_vector_pipeline_end_to_end_and_foundry_v14_live_push(tmp_path: Path) -> None:
    """Verify full run_build on a vector PDF + deterministic offline Foundry v14 live push via injectable transport."""
    pdf_path = build_vector_dungeon_pdf(tmp_path / "vector_sanctum.pdf")
    out_dir = tmp_path / "out"

    recorded_calls: list[dict[str, Any]] = []

    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_s: float,
    ) -> tuple[int, bytes]:
        payload = json.loads(body.decode("utf-8")) if body else None
        recorded_calls.append(
            {"method": method, "url": url, "headers": dict(headers), "payload": payload, "timeout": timeout_s}
        )
        if url.endswith("/api/status"):
            return 200, json.dumps({"active": True, "version": "14.331", "generation": 14}).encode("utf-8")
        if url.endswith("/api/v14/journals"):
            return 200, json.dumps({"created": len(payload["documents"])}).encode("utf-8")
        if url.endswith("/api/v14/scenes"):
            return 201, json.dumps({"sceneId": payload["document"]["_id"]}).encode("utf-8")
        return 404, b'{"error":"not found"}'

    push_cfg = FoundryPushConfig(
        base_url="http://127.0.0.1:30000",
        api_key="test-secret-token",
        world_id="sunken-campaign",
    )

    state = run_build(
        pdf_path,
        out_dir,
        use_ai=False,
        foundry_push=push_cfg,
        foundry_transport=fake_transport,
    )

    assert state["wall_source"] == "pdf_vector"
    assert len(state["walls"]) >= 6
    assert len(state["portals"]) >= 2
    assert len(state["room_polygons"]) == 3
    assert (out_dir / "topology.json").exists()

    # Check Foundry zip contains v14 regions and lights
    with zipfile.ZipFile(out_dir / "foundry_module.zip") as zf:
        scenes = json.loads(zf.read("packs/scenes.json"))
        assert len(scenes[0]["regions"]) == 3
        assert len(scenes[0]["lights"]) >= 2

    # Verify deterministic offline Foundry v14 push sequence & headers
    assert [c["method"] for c in recorded_calls] == ["GET", "POST", "POST"]
    assert recorded_calls[0]["url"] == "http://127.0.0.1:30000/api/status"
    assert recorded_calls[1]["url"] == "http://127.0.0.1:30000/api/v14/journals"
    assert recorded_calls[2]["url"] == "http://127.0.0.1:30000/api/v14/scenes"
    assert recorded_calls[1]["headers"]["Authorization"] == "Bearer test-secret-token"
    assert recorded_calls[1]["headers"]["X-Foundry-World"] == "sunken-campaign"
    assert recorded_calls[2]["payload"]["keepId"] is True
    assert "player_map.png" in recorded_calls[2]["payload"]["assets"]
    assert state["foundry_push"]["ok"] is True
    assert state["foundry_push"]["foundry_version"] == "14.331"
    assert state["foundry_push"]["regions_pushed"] == 3
    assert state["foundry_push"]["lights_pushed"] >= 2

    # Dry-run makes zero transport calls
    dry_calls: list[str] = []
    dry_res = push_to_foundry_v14(
        FoundryPushConfig(base_url="https://foundry.local", dry_run=True),
        "Dry Test",
        np.full((256, 256, 3), 230, dtype=np.uint8),
        [],
        [],
        [],
        [],
        GridInfo(),
        transport=lambda m, u, h, b, t: (dry_calls.append(u) or (200, b"{}")),  # type: ignore[func-returns-value]
    )
    assert dry_res.ok and dry_res.dry_run and not dry_calls

    # Error handling: bad URL scheme & HTTP error status
    with pytest.raises(DelveForgeError):
        push_to_foundry_v14(
            FoundryPushConfig(base_url="file:///etc/passwd"),
            "Bad",
            np.full((64, 64, 3), 230, dtype=np.uint8),
            [],
            [],
            [],
            [],
            GridInfo(),
            transport=fake_transport,
        )
    with pytest.raises(DelveForgeError):
        push_to_foundry_v14(
            FoundryPushConfig(base_url="http://127.0.0.1:30000"),
            "Err",
            np.full((64, 64, 3), 230, dtype=np.uint8),
            [],
            [],
            [],
            [],
            GridInfo(),
            transport=lambda m, u, h, b, t: (401, b'{"error":"unauthorized"}'),
        )

    # Server endpoint /api/foundry/push works offline with injected transport
    srv_calls: list[str] = []

    def srv_transport(m: str, u: str, h: dict[str, str], b: bytes, t: float) -> tuple[int, bytes]:
        srv_calls.append(f"{m} {u}")
        return 200, json.dumps({"ok": True, "version": "14.331"}).encode("utf-8")

    app = create_app(out_dir, use_ai=False, foundry_transport=srv_transport)
    client = TestClient(app)
    push_resp = client.post(
        "/api/foundry/push",
        json={"base_url": "http://127.0.0.1:30000", "api_key": "k", "world_id": "w"},
    )
    assert push_resp.status_code == 200
    assert push_resp.json()["ok"] is True
    assert len(srv_calls) == 3

    # CLI flags: --no-vector-walls + --foundry-url + --foundry-dry-run
    cli_out = tmp_path / "cli_vec_out"
    rc = cli_main(
        [
            "build",
            str(pdf_path),
            "--out",
            str(cli_out),
            "--no-ai",
            "--no-vector-walls",
            "--foundry-url",
            "http://127.0.0.1:30000",
            "--foundry-dry-run",
            "--json",
        ]
    )
    assert rc == 0
    cli_state = json.loads((cli_out / "project_state.json").read_text(encoding="utf-8"))
    assert cli_state["wall_source"] == "raster"
    assert cli_state["foundry_push"]["dry_run"] is True


def test_edge_cases_zero_drawings_degenerate_polylines_and_foundry_timeout(tmp_path: Path) -> None:
    """Verify raster fallback on 0-drawing PDFs, degenerate polylines, empty prose, and live push timeouts."""
    # 1. PDF with zero vector drawings falls back cleanly to raster wall tracing
    pdf_zero = tmp_path / "zero_drawings.pdf"
    img = np.full((512, 512, 3), 240, dtype=np.uint8)
    for k in range(0, 512, 64):
        img[:, k] = 200
        img[k, :] = 200
    img[60:68, 60:452] = 20
    img[444:452, 60:452] = 20
    img[60:452, 60:68] = 20
    img[60:452, 444:452] = 20
    img_path = tmp_path / "raster_only.png"
    Image.fromarray(img).save(img_path)

    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    page.insert_image(fitz.Rect(20, 20, 380, 380), filename=str(img_path))
    doc.save(pdf_zero)
    doc.close()

    vg = extract_pdf_vector_geometry(pdf_zero, 0, 512, 512)
    assert vg.raw_drawing_count == 0
    assert not vg.has_vector_walls
    st = run_build(pdf_zero, tmp_path / "zero_out", use_ai=False)
    assert st["wall_source"] == "raster"
    assert len(st["walls"]) >= 4

    # 2. Degenerate, open, self-intersecting, and non-finite wall polylines in both backends
    open_chain = [
        WallSegment("o1", 0, 0, 100, 0),
        WallSegment("o2", 100, 0, 100, 100),
        WallSegment("o3", 100, 100, 0, 100),
    ]
    bowtie = [
        WallSegment("b1", 0, 0, 100, 100),
        WallSegment("b2", 100, 100, 100, 0),
        WallSegment("b3", 100, 0, 0, 100),
        WallSegment("b4", 0, 100, 0, 0),
    ]
    with_nan = [
        WallSegment("r1", 0, 0, 100, 0),
        WallSegment("r2", 100, 0, 100, 100),
        WallSegment("r3", 100, 100, 0, 100),
        WallSegment("r4", 0, 100, 0, 0),
        WallSegment("bad", float("nan"), 0, 50, 50),
    ]
    for be in ("shapely", "pure"):
        assert polygonize_walls(open_chain, backend=be) == []
        bt_polys = polygonize_walls(bowtie, backend=be)
        assert len(bt_polys) == 2
        nan_polys = polygonize_walls(with_nan, backend=be)
        assert len(nan_polys) == 1
        assert math.isclose(nan_polys[0].area_px, 10000.0, rel_tol=1e-3)

    # 3. Empty room prose and unlabeled pins link safely
    empty_room = RoomEntry(room_id="", heading="", title="", read_aloud=[], body=[])
    assert extract_prose_features(empty_room) == {
        "locked": False,
        "lock_dc": None,
        "lock_directions": [],
        "lights": [],
        "traps": [],
    }
    linked = build_room_topology(
        with_nan[:4],
        [],
        [empty_room],
        [MapPin("pin_empty", "", "", "room", 50.0, 50.0, (45, 45, 55, 55))],
    )
    assert len(linked) == 1
    assert linked[0].pin_ids == ["pin_empty"]

    # 4. Foundry v14 live push: URL control chars, non-finite timeout, and real read timeout -> DelveForgeError
    dummy_rgb = np.full((64, 64, 3), 230, dtype=np.uint8)
    for bad_url in ("http://127.0.0.1:30000\nX-Inject: 1", "http://127.0.0.1:30000 /bad", "http://"):
        with pytest.raises(DelveForgeError):
            push_to_foundry_v14(
                FoundryPushConfig(base_url=bad_url, dry_run=True),
                "Bad URL",
                dummy_rgb,
                [],
                [],
                [],
                [],
                GridInfo(),
            )
    for bad_timeout in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(DelveForgeError):
            push_to_foundry_v14(
                FoundryPushConfig(base_url="http://127.0.0.1:30000", timeout_s=bad_timeout, dry_run=True),
                "Bad Timeout",
                dummy_rgb,
                [],
                [],
                [],
                [],
                GridInfo(),
            )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    done_ev = threading.Event()

    def _stall_server() -> None:
        try:
            conn, _ = srv.accept()
            done_ev.wait(timeout=2.0)
            conn.close()
        except OSError:
            pass
        finally:
            srv.close()

    thread = threading.Thread(target=_stall_server, daemon=True)
    thread.start()
    try:
        with pytest.raises(DelveForgeError, match="timed out"):
            push_to_foundry_v14(
                FoundryPushConfig(base_url=f"http://127.0.0.1:{port}", timeout_s=0.15),
                "Timeout Test",
                dummy_rgb,
                [],
                [],
                [],
                [],
                GridInfo(),
            )
    finally:
        done_ev.set()
        thread.join(timeout=2.0)


def test_uvtt_lights_and_obsidian_topology_export(tmp_path: Path) -> None:
    """Verify UVTT .dd2vtt lights conversion and Obsidian adjacent wikilinks, locks, lights, and traps."""
    img = np.full((640, 640, 3), 230, dtype=np.uint8)
    grid = GridInfo(pixels_per_grid=64)

    # Backwards compatible default (room_polygons=None) keeps lights empty
    empty_uvtt = build_dd2vtt_payload(img, [], [], grid)
    assert empty_uvtt["lights"] == []

    poly_1 = RoomPolygon(
        polygon_id="poly_1",
        vertices=[(64, 64), (320, 64), (320, 320), (64, 320)],
        area_px=65536.0,
        centroid=(192.0, 192.0),
        bbox=(64, 64, 320, 320),
        room_id="1",
        adjacent_room_ids=["2"],
        lights=[
            RoomLight(
                light_id="light_1",
                room_id="1",
                x=192.0,
                y=128.0,
                bright=20.0,
                dim=40.0,
                color="#FFAD5C",
                animation_type="torch",
                source_text="Wall torches cast warm light",
            ),
            RoomLight(
                light_id="light_2",
                room_id="1",
                x=128.0,
                y=192.0,
                bright=0.0,
                dim=0.0,
                color="",
                animation_type="pulse",
                source_text="Dim rune",
            ),
            RoomLight(
                light_id="light_nan",
                room_id="1",
                x=float("nan"),
                y=100.0,
                bright=10.0,
                dim=20.0,
            ),
        ],
    )
    poly_2 = RoomPolygon(
        polygon_id="poly_2",
        vertices=[(320, 64), (576, 64), (576, 320), (320, 320)],
        area_px=65536.0,
        centroid=(448.0, 192.0),
        bbox=(320, 64, 576, 320),
        room_id="2",
        adjacent_room_ids=["1", "poly_99"],
        locked=True,
        lock_dc=15,
        traps=[
            RoomTrap(
                trap_id="trap_1",
                room_id="2",
                x=448.0,
                y=192.0,
                name="poison needle trap",
                dc=14,
                damage="1d10 poison damage",
                description="Needle springs from the lock cylinder.",
            )
        ],
    )

    uvtt_file = export_dd2vtt(tmp_path / "lit.dd2vtt", img, [], [], grid, room_polygons=[poly_1, poly_2])
    uvtt = json.loads(uvtt_file.read_text(encoding="utf-8"))
    assert len(uvtt["lights"]) == 2
    assert uvtt["lights"][0] == {
        "position": {"x": 3.0, "y": 2.0},
        "range": 8.0,
        "intensity": 0.8,
        "color": "ffad5c",
        "shadows": True,
    }
    assert uvtt["lights"][1] == {
        "position": {"x": 2.0, "y": 3.0},
        "range": 0.2,
        "intensity": 0.5,
        "color": "ffaa33",
        "shadows": True,
    }

    adv = AdventureData(
        title="Torchlit Keep",
        rooms=[
            RoomEntry(room_id="1", heading="1. Torchlit Entry", title="Torchlit Entry"),
            RoomEntry(room_id="2", heading="2. Vault", title="Vault"),
        ],
    )
    obs_dir = export_obsidian_vault(
        tmp_path / "obs",
        adv.title,
        img,
        img,
        adv,
        [],
        room_polygons=[poly_1, poly_2],
    )
    r1_md = (obs_dir / "Rooms" / "1 - Torchlit Entry.md").read_text(encoding="utf-8")
    r2_md = (obs_dir / "Rooms" / "2 - Vault.md").read_text(encoding="utf-8")
    assert "## Adjacent Rooms" in r1_md
    assert "[[Rooms/2 - Vault|2. Vault]]" in r1_md
    assert "## Lighting" in r1_md
    assert "Wall torches cast warm light (20 ft bright / 40 ft dim)" in r1_md
    assert "## Adjacent Rooms" in r2_md
    assert "[[Rooms/1 - Torchlit Entry|1. Torchlit Entry]]" in r2_md
    assert "poly_99" not in r2_md
    assert "## Locked Entry" in r2_md
    assert "Locked door (DC 15)" in r2_md
    assert "> [!warning] Trap: poison needle trap" in r2_md
    assert "DC 14 · 1d10 poison damage" in r2_md
    assert "Needle springs from the lock cylinder." in r2_md


def test_vector_worked_example_uvtt_obsidian_and_export_refresh(tmp_path: Path) -> None:
    """Verify full vector PDF exports UVTT lights, Obsidian topology, and refreshes stale state on export_from_state."""
    pdf_path = build_vector_dungeon_pdf(tmp_path / "worked_vector.pdf")
    out_dir = tmp_path / "worked_out"

    state = run_build(pdf_path, out_dir, use_ai=False)
    assert state["wall_source"] == "pdf_vector"

    dd2 = json.loads((out_dir / "map.dd2vtt").read_text(encoding="utf-8"))
    assert len(dd2["lights"]) >= 2
    ppg = dd2["resolution"]["pixels_per_grid"]
    assert all(
        0.0 <= lt["position"]["x"] <= state["width"] / ppg
        and 0.0 <= lt["position"]["y"] <= state["height"] / ppg
        and lt["range"] > 0
        and lt["shadows"] is True
        and not lt["color"].startswith("#")
        for lt in dd2["lights"]
    )

    r1_md = (out_dir / "obsidian" / "Rooms" / "1 - Torchlit Nave.md").read_text(encoding="utf-8")
    r2_md = (out_dir / "obsidian" / "Rooms" / "2 - Guarded Reliquary.md").read_text(encoding="utf-8")
    assert "[[Rooms/2 - Guarded Reliquary|2. Guarded Reliquary]]" in r1_md
    assert "## Lighting" in r1_md
    assert "Locked door (DC 15)" in r1_md
    assert "> [!warning] Trap" in r2_md

    # Simulate stale pre-edit state['room_polygons'] + deleted room wall edit before Save & Export
    orig_poly_count = len(state["room_polygons"])
    assert orig_poly_count == 3
    state["room_polygons"] = []
    # Remove the horizontal divider walls in right half (y ~ 500) so rooms 2 & 3 merge into 2 total polygons
    state["walls"] = [w for w in state["walls"] if not (abs(w["y0"] - 500.0) <= 6.0 and abs(w["y1"] - 500.0) <= 6.0)]
    state["portals"] = [p for p in state["portals"] if not (abs(p["y0"] - 500.0) <= 10.0 and abs(p["y1"] - 500.0) <= 10.0)]

    paths = export_from_state(out_dir, state)
    assert "topology_json" in paths
    refreshed_topo = json.loads((out_dir / "topology.json").read_text(encoding="utf-8"))
    assert len(refreshed_topo) == 2
    assert len(state["room_polygons"]) == 2
    persisted = json.loads((out_dir / "project_state.json").read_text(encoding="utf-8"))
    assert len(persisted["room_polygons"]) == 2
    assert persisted["topology_json"] == str(out_dir / "topology.json")


def test_server_retrace_preserves_vectors_atomic_rollback_and_ui_routes(tmp_path: Path) -> None:
    """Verify retrace preserves vector walls, bad upload rolls back atomically, and UI/Foundry dry-run work."""
    pdf_vec = build_vector_dungeon_pdf(tmp_path / "vec_srv.pdf")
    work_dir = tmp_path / "srv_v12"
    transport_hits: list[str] = []

    def dry_guard_transport(m: str, u: str, h: dict[str, str], b: bytes, t: float) -> tuple[int, bytes]:
        transport_hits.append(f"{m} {u}")
        return 200, b"{}"

    app = create_app(work_dir, use_ai=False, foundry_transport=dry_guard_transport)
    client = TestClient(app)

    # Workbench HTML exposes all v1.2.0 controls
    html = client.get("/").text
    for token in (
        'id="vectorCheck"',
        'id="showRegions"',
        '/api/download/topology',
        'id="foundryPushForm"',
        'id="foundryBaseUrl"',
        'id="foundryApiKey"',
        'id="foundryWorldId"',
        'id="foundryDryRun"',
    ):
        assert token in html

    # Upload vector PDF
    up = client.post("/api/upload", files={"file": ("vec_srv.pdf", pdf_vec.read_bytes(), "application/pdf")})
    assert up.status_code == 200
    up_body = up.json()
    assert up_body["wall_source"] == "pdf_vector"
    assert up_body["downloads"]["topology"] == "/api/download/topology"
    assert Path(up_body["pdf_path"]).parent.resolve() == work_dir.resolve()
    assert all(
        Path(c["image_path"]).resolve().is_relative_to(work_dir.resolve())
        for c in up_body["candidates"]
    )
    assert ".upload_stage_" not in json.dumps(up_body)

    # Snapshot workspace artifacts prior to broken upload
    watched_files = [
        work_dir / "player_map.png",
        work_dir / "dm_map.png",
        work_dir / "project_state.json",
        work_dir / "pins.json",
        work_dir / "rooms.json",
        work_dir / "topology.json",
        work_dir / "map.dd2vtt",
        work_dir / "foundry_module.zip",
        work_dir / "obsidian" / "00 - Overview.md",
    ]
    snapshots = {p: p.read_bytes() for p in watched_files}
    prev_state = client.get("/api/state").json()

    # Corrupt PDF upload returns 400 and leaves prior workspace + memory intact
    bad_up = client.post(
        "/api/upload",
        files={"file": ("corrupt.pdf", b"%PDF-broken-not-valid", "application/pdf")},
    )
    assert bad_up.status_code == 400
    for p, expected_bytes in snapshots.items():
        assert p.exists() and p.read_bytes() == expected_bytes, f"Artifact altered by failed upload: {p}"
    assert not list(work_dir.glob(".upload_stage_*"))
    assert not list(work_dir.glob(".upload_backup_*"))
    assert client.get("/api/state").json()["title"] == prev_state["title"]

    # Re-Trace without explicit use_vector_walls preserves pdf_vector
    rt_default = client.post("/api/retrace", json={"wall_threshold": 95, "wall_min_thickness": 3})
    assert rt_default.status_code == 200
    assert rt_default.json()["wall_source"] == "pdf_vector"

    # Re-Trace with use_vector_walls=False switches to raster and remembers preference
    rt_raster = client.post(
        "/api/retrace",
        json={"wall_threshold": 95, "wall_min_thickness": 3, "use_vector_walls": False},
    )
    assert rt_raster.status_code == 200
    assert rt_raster.json()["wall_source"] == "raster"
    assert rt_raster.json()["params"]["use_vector_walls"] is False

    rt_inherit = client.post("/api/retrace", json={"wall_threshold": 95, "wall_min_thickness": 3})
    assert rt_inherit.status_code == 200
    assert rt_inherit.json()["wall_source"] == "raster"

    # Re-Trace with use_vector_walls=True restores pdf_vector
    rt_vec_again = client.post(
        "/api/retrace",
        json={"wall_threshold": 95, "wall_min_thickness": 3, "use_vector_walls": True},
    )
    assert rt_vec_again.status_code == 200
    assert rt_vec_again.json()["wall_source"] == "pdf_vector"

    # /api/process respects use_vector_walls flag
    proc_raster = client.post("/api/process", json={"wall_threshold": 95, "use_vector_walls": False})
    assert proc_raster.status_code == 200
    assert proc_raster.json()["wall_source"] == "raster"
    proc_vec = client.post("/api/process", json={"wall_threshold": 95, "use_vector_walls": True})
    assert proc_vec.status_code == 200
    assert proc_vec.json()["wall_source"] == "pdf_vector"

    # /api/download/topology serves fresh JSON with no-store
    topo_dl = client.get("/api/download/topology")
    assert topo_dl.status_code == 200
    assert topo_dl.headers.get("cache-control") == "no-store"
    assert len(topo_dl.json()) == 3

    # /api/foundry/push dry-run validates payload with zero HTTP transport calls
    dry_res = client.post(
        "/api/foundry/push",
        json={"base_url": "http://127.0.0.1:30000", "dry_run": True},
    )
    assert dry_res.status_code == 200
    dry_body = dry_res.json()
    assert dry_body["ok"] is True
    assert dry_body["dry_run"] is True
    assert dry_body["regions_pushed"] == 3
    assert dry_body["lights_pushed"] >= 2
    assert not transport_hits

    # Also confirm /api/export returns refreshed room_polygons/portals
    exp_res = client.post("/api/export")
    assert exp_res.status_code == 200
    exp_body = exp_res.json()
    assert len(exp_body["room_polygons"]) == 3
    assert exp_body["wall_source"] == "pdf_vector"
