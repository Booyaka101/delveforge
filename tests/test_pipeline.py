"""End-to-end and edge-case test suite for DelveForge."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from delveforge.cli import main as cli_main
from delveforge.map_scrub import scrub_map
from delveforge.models import DelveForgeError, RoomEntry
from delveforge.pipeline import export_from_state, run_build
from delveforge.room_parser import parse_room_heading, parse_rooms
from delveforge.server import create_app
from delveforge.wall_trace import detect_grid, trace_walls_and_portals


def _load_font(size: int = 24) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fp in ("C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def build_synthetic_dungeon_map(
    size: int = 1024,
    grid_px: int = 64,
    with_hatch: bool = False,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Generate a 1024x1024 textured gridded dungeon map with rooms 1, 2, 3, secret S, and doors.

    Returns (rgb_array, label_boxes) where label_boxes maps token -> (x0, y0, x1, y1).
    """
    rng = np.random.default_rng(42)
    # Subtle stone floor texture (~mean 224, std ~5.5) so variance matching is testable
    base = 224 + rng.integers(-8, 9, size=(size, size), dtype=np.int16)
    img = np.clip(np.repeat(base[:, :, None], 3, axis=2), 0, 255).astype(np.uint8)

    # Faint 1px 64px square grid lines
    for pos in range(0, size, grid_px):
        img[:, pos : pos + 1] = np.clip(img[:, pos : pos + 1].astype(np.int16) - 42, 0, 255).astype(np.uint8)
        img[pos : pos + 1, :] = np.clip(img[pos : pos + 1, :].astype(np.int16) - 42, 0, 255).astype(np.uint8)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)

    # Thick structural dungeon walls (8px wide, dark #181818)
    # Outer rectangle: (128, 128) .. (896, 896)
    w_col = (24, 24, 24)
    # Top, bottom, left, right outer walls
    draw.rectangle((124, 124, 900, 132), fill=w_col)
    draw.rectangle((124, 892, 900, 900), fill=w_col)
    draw.rectangle((124, 124, 132, 900), fill=w_col)
    draw.rectangle((892, 124, 900, 900), fill=w_col)

    # Vertical divider at x=512 with a 64px doorway gap at y=288..352
    draw.rectangle((508, 132, 516, 288), fill=w_col)
    draw.rectangle((508, 352, 516, 892), fill=w_col)
    # Door leaf across vertical doorway (2px dark brown rectangle so portal detector finds it)
    draw.rectangle((510, 294, 514, 346), fill=(110, 62, 28))

    # Horizontal divider in right half (x=512..896) at y=512 with a 64px doorway gap at x=672..736
    draw.rectangle((516, 508, 672, 516), fill=w_col)
    draw.rectangle((736, 508, 892, 516), fill=w_col)
    draw.rectangle((678, 510, 730, 514), fill=(110, 62, 28))

    if with_hatch:
        # Thin 1px cross-hatch ticks outside outer walls (should be suppressed)
        for offset in range(136, 888, 12):
            draw.line((108, offset, 120, offset - 8), fill=(40, 40, 40), width=1)
            draw.line((904, offset, 916, offset - 8), fill=(40, 40, 40), width=1)

    font = _load_font(28)
    tokens = {
        "1": (320, 480),
        "2": (704, 320),
        "3": (704, 704),
        "S": (486, 704),  # Secret marker beside the solid lower divider wall
    }
    label_boxes: dict[str, tuple[int, int, int, int]] = {}
    for tok, (cx, cy) in tokens.items():
        tb = draw.textbbox((0, 0), tok, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = cx - tw // 2 - tb[0]
        ty = cy - th // 2 - tb[1]
        draw.text((tx, ty), tok, fill=(18, 18, 18), font=font)
        pad = 6
        label_boxes[tok] = (cx - tw // 2 - pad, cy - th // 2 - pad, cx + tw // 2 + pad, cy + th // 2 + pad)

    return np.asarray(pil, dtype=np.uint8), label_boxes


def build_synthetic_4page_pdf(out_pdf: Path, with_hatch: bool = False) -> tuple[Path, dict[str, tuple[int, int, int, int]]]:
    """Create a 4-page RPG dungeon PDF matching the brief's worked example."""
    map_rgb, label_boxes = build_synthetic_dungeon_map(1024, 64, with_hatch=with_hatch)
    map_png_path = out_pdf.parent / "_tmp_map.png"
    Image.fromarray(map_rgb).save(map_png_path)

    doc = fitz.open()

    # Page 1: Title & overview
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((60, 90), "The Sunken Cistern", fontsize=22, fontname="helv")
    p1.insert_text(
        (60, 140),
        "A short dungeon delve beneath the old aqueduct for levels 1 to 3.",
        fontsize=12,
        fontname="helv",
    )

    # Page 2: Embedded 1024x1024 dungeon map
    p2 = doc.new_page(width=612, height=792)
    p2.insert_image(fitz.Rect(56, 146, 556, 646), filename=str(map_png_path))

    # Page 3: 2-column room key (1, 2 starting in col 2 and continuing onto Page 4)
    p3 = doc.new_page(width=612, height=792)
    # Left column: Room 1
    p3.insert_text((48, 72), "1. Flooded Cistern", fontsize=13, fontname="hebo")
    # Shaded read-aloud box
    p3.draw_rect(fitz.Rect(46, 86, 286, 152), color=(0.4, 0.4, 0.4), fill=(0.93, 0.92, 0.88))
    p3.insert_textbox(
        fitz.Rect(52, 92, 280, 148),
        "Read Aloud: Cold brackish water laps against cracked flagstones as lantern light dances across the arches.",
        fontsize=10,
        fontname="heit",
    )
    p3.insert_textbox(
        fitz.Rect(48, 164, 284, 300),
        "Two Giant Rats nest atop the dry ledge near the eastern sluice gate. Searching the basin reveals a rusted iron key.",
        fontsize=10,
        fontname="helv",
    )

    # Right column: Room 2 start + statblock table
    p3.insert_text((324, 72), "2. Guarded Crypt", fontsize=13, fontname="hebo")
    p3.insert_textbox(
        fitz.Rect(324, 92, 560, 175),
        "Stone sarcophagi line the north and south walls. An undead sentinel watches the western door.",
        fontsize=10,
        fontname="helv",
    )
    p3.insert_textbox(
        fitz.Rect(324, 185, 560, 250),
        "Skeleton Guard\nAC 13 | HP 18 | Speed 30 ft.\nSTR 10 DEX 14 CON 15",
        fontsize=9.5,
        fontname="cour",
    )

    # Page 4: Room 2 page-break continuation + Room 3 + Secret note
    p4 = doc.new_page(width=612, height=792)
    p4.insert_textbox(
        fitz.Rect(48, 72, 284, 145),
        "Treasure (continued from Crypt): Inside the northern sarcophagus lies a silver signet ring worth 45 gp.",
        fontsize=10,
        fontname="helv",
    )
    p4.insert_text((48, 170), "3. Bone Vault", fontsize=13, fontname="hebo")
    p4.insert_textbox(
        fitz.Rect(48, 188, 284, 290),
        "Stacked ossuary shelves conceal a heavy brass coffer behind loose masonry.",
        fontsize=10,
        fontname="helv",
    )
    p4.insert_text((324, 72), "S1. Hidden Ossuary", fontsize=13, fontname="hebo")
    p4.insert_textbox(
        fitz.Rect(324, 92, 560, 175),
        "A pivoting stone slab opens into a narrow dusty crawlspace.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(str(out_pdf))
    doc.close()
    map_png_path.unlink(missing_ok=True)
    return out_pdf, label_boxes


def test_room_heading_patterns() -> None:
    assert parse_room_heading("1. Flooded Cistern") == ("1", "Flooded Cistern")
    assert parse_room_heading("1A. Side Alcove") == ("1A", "Side Alcove")
    assert parse_room_heading("Area 4: Guard Post") == ("4", "Guard Post")
    assert parse_room_heading("Area A: Entry Vestibule") == ("A", "Entry Vestibule")
    assert parse_room_heading("S. Hidden Switch — East") == ("S", "Hidden Switch — East")
    assert parse_room_heading("Room 12 - Grand Treasury") == ("12", "Grand Treasury")
    assert parse_room_heading("1. The party walks down a very long corridor into darkness and notices many shadows.") is None


def test_worked_example_end_to_end(tmp_path: Path) -> None:
    pdf_path, label_boxes = build_synthetic_4page_pdf(tmp_path / "dungeon.pdf")
    out_dir = tmp_path / "out"

    state = run_build(pdf_path, out_dir, use_ai=False)

    assert state["selected_candidate"].startswith("p2_emb")
    assert state["width"] == 1024 and state["height"] == 1024
    assert len(state["rooms"]) >= 3

    # 1. Verify label removal: pixel variance inside label boxes matches surrounding floor texture
    player_rgb = np.asarray(Image.open(out_dir / "player_map.png").convert("RGB"))
    player_gray = cv2.cvtColor(player_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    for tok, (x0, y0, x1, y1) in label_boxes.items():
        box_patch = player_gray[y0:y1, x0:x1]
        # Surrounding floor samples around label box (excluding walls and 1px grid lines)
        ring_crop = player_gray[max(0, y0 - 20) : min(1024, y1 + 20), max(0, x0 - 20) : min(1024, x1 + 20)]
        mask_ring = np.ones(ring_crop.shape, dtype=bool)
        ry0, rx0 = y0 - max(0, y0 - 20), x0 - max(0, x0 - 20)
        mask_ring[ry0 : ry0 + (y1 - y0), rx0 : rx0 + (x1 - x0)] = False
        floor_vals = ring_crop[mask_ring]
        clean_floor = floor_vals[floor_vals > 195.0]
        box_var = float(np.var(box_patch))
        floor_var = float(np.var(clean_floor))
        assert box_patch.min() > 140.0, f"Dark glyph residue remains inside label '{tok}'"
        assert abs(box_var - floor_var) < 80.0, f"Variance mismatch inside '{tok}': {box_var} vs {floor_var}"

    # 2. Verify .dd2vtt grid, walls, portals, and absence of interior grid walls
    dd2 = json.loads((out_dir / "map.dd2vtt").read_text(encoding="utf-8"))
    assert dd2["resolution"]["pixels_per_grid"] == 64
    assert dd2["resolution"]["map_size"] == {"x": 16.0, "y": 16.0}
    assert len(dd2["line_of_sight"]) > 0
    assert len(dd2["portals"]) >= 2

    # Ensure no traced wall lies across open interior floor of Room 1 (x in [180..460], y in [180..840])
    for seg in dd2["line_of_sight"]:
        mx = 0.5 * (seg[0]["x"] + seg[1]["x"]) * 64.0
        my = 0.5 * (seg[0]["y"] + seg[1]["y"]) * 64.0
        assert not (180 < mx < 460 and 180 < my < 840), f"Unexpected interior grid wall at ({mx}, {my})"

    # 3. Verify Foundry VTT zip contents & Note pin linkage
    with zipfile.ZipFile(out_dir / "foundry_module.zip") as zf:
        names = set(zf.namelist())
        assert {"module.json", "packs/scenes.json", "packs/journals.json", "assets/player_map.png", "scripts/delveforge-import.mjs"} <= names
        manifest = json.loads(zf.read("module.json"))
        assert manifest["compatibility"]["minimum"] == "11"
        assert manifest["compatibility"]["verified"] == "14"

        journals = json.loads(zf.read("packs/journals.json"))
        scenes = json.loads(zf.read("packs/scenes.json"))
        journal_ids = {j["_id"]: j for j in journals}
        notes = scenes[0]["notes"]
        room_notes = [n for n in notes if n["flags"]["delveforge"]["roomId"] in {"1", "2", "3"}]
        assert len(room_notes) == 3

        for n in room_notes:
            rid = n["flags"]["delveforge"]["roomId"]
            x0, y0, x1, y1 = label_boxes[rid]
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            assert math.hypot(n["x"] - cx, n["y"] - cy) <= 6.0
            assert n["entryId"] in journal_ids
            assert rid in journal_ids[n["entryId"]]["name"]

    # 4. Verify Obsidian Vault + multi-page room continuation
    obs = out_dir / "obsidian"
    assert (obs / "00 - Overview.md").exists()
    crypt_md = (obs / "Rooms" / "2 - Guarded Crypt.md").read_text(encoding="utf-8")
    assert "Silver signet ring" in crypt_md or "continued from Crypt" in crypt_md
    cistern_md = (obs / "Rooms" / "1 - Flooded Cistern.md").read_text(encoding="utf-8")
    assert "> [!quote] Read Aloud" in cistern_md


def test_scanned_pdf_ocr_routing_and_split_columns(tmp_path: Path) -> None:
    """Verify image-only PDFs route to OCR runner and preserve multi-column reading order."""
    pdf_path = tmp_path / "scanned.pdf"
    # Create an image-only PDF page with zero selectable text
    im = Image.new("RGB", (600, 800), "white")
    ImageDraw.Draw(im).text((40, 40), "Area 4: Guard Post", fill="black")
    img_p = tmp_path / "scan_page.png"
    im.save(img_p)

    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_image(fitz.Rect(0, 0, 612, 792), filename=str(img_p))
    doc.save(str(pdf_path))
    doc.close()

    called_pages: list[int] = []

    def fake_ocr(_img: np.ndarray, page_index: int) -> list[dict]:
        called_pages.append(page_index)
        return [
            {"page_index": page_index, "bbox": (40, 40, 260, 70), "text": "Area 4: Guard Post", "source_label": "paragraph_title"},
            {"page_index": page_index, "bbox": (40, 80, 260, 150), "text": "Two halberds lean beside a shuttered slit.", "source_label": "text"},
            {"page_index": page_index, "bbox": (320, 40, 560, 70), "text": "Room 12: Treasury", "source_label": "paragraph_title"},
            {"page_index": page_index, "bbox": (320, 80, 560, 150), "text": "Locked ironbound chests.", "source_label": "text"},
        ]

    adv = parse_rooms(pdf_path, ocr_mode="auto", ocr_runner=fake_ocr)
    assert called_pages == [0]
    assert [r.room_id for r in adv.rooms] == ["4", "12"]
    assert adv.rooms[0].title == "Guard Post"
    assert "halberds" in adv.rooms[0].body[0]


def test_faint_hex_grid_and_hatch_suppression(tmp_path: Path) -> None:
    """Verify 60-degree hex detection and hatch thickness filtering."""
    # Hex grid synthetic image (60-degree lines every 48px)
    h, w = 512, 512
    hex_img = np.full((h, w, 3), 235, dtype=np.uint8)
    for angle in (60.0, 120.0):
        rad = math.radians(angle)
        nx, ny = -math.sin(rad), math.cos(rad)
        for d in range(-600, 1100, 48):
            p0 = (int(d * nx - 800 * math.cos(rad)), int(d * ny - 800 * math.sin(rad)))
            p1 = (int(d * nx + 800 * math.cos(rad)), int(d * ny + 800 * math.sin(rad)))
            cv2.line(hex_img, p0, p1, (185, 185, 185), 1)
    ginfo = detect_grid(hex_img)
    assert ginfo.grid_type == "hex"
    assert abs(ginfo.pixels_per_grid - 48) <= 2

    # Verify non-64 square grid detection (proves detector measures period rather than defaulting to 64)
    sq72, _ = build_synthetic_dungeon_map(1008, 72)
    g72 = detect_grid(sq72)
    assert g72.grid_type == "square"
    assert abs(g72.pixels_per_grid - 72) <= 2

    # Artistic hatch suppression on dungeon map (zero false walls AND zero false badge/T pins on hatch lines)
    hatched_rgb, _ = build_synthetic_dungeon_map(1024, 64, with_hatch=True)
    _, hatch_pins, _, _ = scrub_map(hatched_rgb, rooms=[RoomEntry(room_id=rid, heading=f"{rid}. R", title="R") for rid in ("1", "2", "3", "S1")])
    assert {p.label for p in hatch_pins} == {"1", "2", "3", "S"}
    walls, _, _, _ = trace_walls_and_portals(hatched_rgb, wall_min_thickness=3, hatch_suppression=True)
    # Verify outer hatch region (x < 121) generated zero stray hatch walls
    assert all(max(w_seg.x0, w_seg.x1) >= 120 for w_seg in walls)


def test_cli_and_error_handling(tmp_path: Path) -> None:
    """Verify CLI build + clean error reporting on missing/corrupt/empty files."""
    # Missing PDF
    rc_missing = cli_main(["build", str(tmp_path / "does_not_exist.pdf"), "--out", str(tmp_path / "o1")])
    assert rc_missing == 1

    # Corrupt 0-byte PDF
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    rc_empty = cli_main(["build", str(empty_pdf), "--out", str(tmp_path / "o2")])
    assert rc_empty == 1

    # Real CLI build with --no-ai --json
    pdf_path, _ = build_synthetic_4page_pdf(tmp_path / "cli_dungeon.pdf")
    out_dir = tmp_path / "cli_out"
    rc_ok = cli_main(["build", str(pdf_path), "--out", str(out_dir), "--no-ai", "--json"])
    assert rc_ok == 0
    assert (out_dir / "player_map.png").exists()
    assert (out_dir / "map.dd2vtt").exists()
    assert (out_dir / "foundry_module.zip").exists()


def test_fastapi_server_workflow(tmp_path: Path) -> None:
    """Verify server upload, state update, retrace with eraser, and export download."""
    pdf_path, _ = build_synthetic_4page_pdf(tmp_path / "srv_dungeon.pdf")
    app = create_app(tmp_path / "srv_work", use_ai=False)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"

    # Reject non-PDF upload cleanly
    bad_up = client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_up.status_code == 400

    # Upload real PDF
    up = client.post("/api/upload", files={"file": ("srv_dungeon.pdf", pdf_path.read_bytes(), "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    assert body["has_project"] is True
    assert len(body["pins"]) >= 3

    # Drag first pin and save
    pins = body["pins"]
    pins[0]["x"] += 15.0
    pins[0]["y"] += 10.0
    put_res = client.put("/api/state", json={"pins": pins})
    assert put_res.status_code == 200

    # Re-trace with an eraser box
    retrace = client.post(
        "/api/retrace",
        json={"wall_threshold": 95, "wall_min_thickness": 3, "hatch_suppression": True, "grid_size": 64, "erase_rects": [[0, 0, 50, 50]]},
    )
    assert retrace.status_code == 200

    # Export and download artifacts
    exp = client.post("/api/export")
    assert exp.status_code == 200
    assert client.get("/api/download/dd2vtt").status_code == 200
    assert client.get("/api/download/foundry").status_code == 200
    assert client.get("/api/download/player_map").status_code == 200
    obs_res = client.get("/api/download/obsidian")
    assert obs_res.status_code == 200
    assert len(obs_res.content) > 500


def test_one_page_dungeon_secret_link_and_overview_preservation(tmp_path: Path) -> None:
    """Ensure 1-page PDFs still parse rooms, link S->S1, omit legacy grid keys, and keep Overview."""
    map_rgb, _ = build_synthetic_dungeon_map(1024, 64)
    map_png = tmp_path / "onepage_map.png"
    Image.fromarray(map_rgb).save(map_png)

    one_pdf = tmp_path / "onepage.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=792, height=612)
    pg.insert_image(fitz.Rect(24, 24, 424, 424), filename=str(map_png))
    pg.insert_text((450, 56), "One Page Crypt", fontsize=16, fontname="hebo")
    pg.insert_textbox(fitz.Rect(450, 74, 760, 120), "An ancient tomb carved into chalk cliffs.", fontsize=10, fontname="helv")
    pg.insert_text((450, 145), "1. Entry Hall", fontsize=12, fontname="hebo")
    pg.insert_textbox(fitz.Rect(450, 160, 760, 220), "Dusty flagstones lead deeper north.", fontsize=10, fontname="helv")
    pg.insert_text((450, 240), "S1. Hidden Passage", fontsize=12, fontname="hebo")
    pg.insert_textbox(fitz.Rect(450, 255, 760, 320), "A pivoting block opens silently.", fontsize=10, fontname="helv")
    doc.save(str(one_pdf))
    doc.close()

    out_dir = tmp_path / "one_out"
    state = run_build(one_pdf, out_dir, use_ai=False)
    assert [r["room_id"] for r in state["rooms"]] == ["1", "S1"]

    with zipfile.ZipFile(out_dir / "foundry_module.zip") as zf:
        journals = json.loads(zf.read("packs/journals.json"))
        scenes = json.loads(zf.read("packs/scenes.json"))
        jids = {j["_id"] for j in journals}
        assert "gridType" not in scenes[0]
        assert isinstance(scenes[0]["grid"], dict)
        secret_notes = [n for n in scenes[0]["notes"] if n["flags"]["delveforge"]["kind"] == "secret"]
        assert secret_notes and secret_notes[0]["entryId"] in jids
        for n in scenes[0]["notes"]:
            assert n["entryId"] is None or len(n["entryId"]) == 16

    export_from_state(out_dir, state)
    overview_md = (out_dir / "obsidian" / "00 - Overview.md").read_text(encoding="utf-8")
    assert "ancient tomb carved into chalk cliffs" in overview_md
    assert "![[assets/dm_map.png]]" in overview_md

    with pytest.raises(DelveForgeError):
        run_build(one_pdf, tmp_path / "bad_page", page=0, use_ai=False)


def test_colored_walls_blueprint_and_highres_glyphs() -> None:
    """Verify colored TSR-blue walls, dark-mode blueprint white walls, and >1200px glyph scaling."""
    # 1. TSR blue walls on light parchment with default threshold=95
    tsr = np.full((640, 640, 3), (242, 234, 218), dtype=np.uint8)
    cv2.rectangle(tsr, (96, 96), (544, 544), (45, 115, 190), thickness=8)
    walls_tsr, _, _, _ = trace_walls_and_portals(tsr, wall_threshold=95, wall_min_thickness=3)
    assert len(walls_tsr) >= 4

    # 2. Dark-mode blueprint (bright white 6px walls on dark navy floor + faint 64px lighter grid + doorway)
    bp = np.full((640, 640, 3), (26, 34, 46), dtype=np.uint8)
    for gpos in range(0, 640, 64):
        bp[:, gpos : gpos + 1] = (68, 86, 108)
        bp[gpos : gpos + 1, :] = (68, 86, 108)
    cv2.rectangle(bp, (64, 64), (576, 576), (236, 242, 248), thickness=6)
    # Divider with a 64px doorway gap and an open 64px archway (upper gap has no door leaf -> 0 portals; lower has door leaf -> portal)
    cv2.line(bp, (320, 64), (320, 192), (236, 242, 248), thickness=6)
    cv2.line(bp, (320, 256), (320, 384), (236, 242, 248), thickness=6)
    cv2.line(bp, (320, 448), (320, 576), (236, 242, 248), thickness=6)
    cv2.rectangle(bp, (318, 392), (322, 440), (236, 242, 248), thickness=-1)
    walls_bp, portals_bp, g_bp, wall_mask_bp = trace_walls_and_portals(bp, wall_threshold=95, wall_min_thickness=3)
    assert g_bp.grid_type == "square" and abs(g_bp.pixels_per_grid - 64) <= 2
    assert len(walls_bp) >= 4
    # Exactly the lower doorway (near y=416) gets a portal; open upper archway (y=224) stays open
    assert len(portals_bp) == 1 and abs(portals_bp[0].center[1] - 416.0) <= 18.0
    # Center of left dark floor must NOT be flooded as wall
    assert wall_mask_bp[320, 190] == 0

    # 3. High-resolution 2400x2400 battlemap with a large 72px bare room numeral "1"
    hi = np.full((2400, 2400, 3), 232, dtype=np.uint8)
    pil_hi = Image.fromarray(hi)
    draw_hi = ImageDraw.Draw(pil_hi)
    font_hi = _load_font(78)
    draw_hi.text((1160, 1140), "1", fill=(20, 20, 20), font=font_hi)
    hi_rgb = np.asarray(pil_hi, dtype=np.uint8)
    cleaned_hi, pins_hi, _, _ = scrub_map(hi_rgb, rooms=[RoomEntry(room_id="1", heading="1. Vault", title="Vault")])
    assert any(p.label == "1" for p in pins_hi)
    assert cleaned_hi[1150:1240, 1150:1230].min() > 150


def test_server_scrub_brush_undo_and_workspace_cleanup(tmp_path: Path) -> None:
    """Verify /api/scrub + /api/scrub/undo, process preserving use_ai=False, and stale obsidian cleanup."""
    pdf_a, _ = build_synthetic_4page_pdf(tmp_path / "dungeon_a.pdf")
    app = create_app(tmp_path / "srv_scrub", use_ai=False)
    client = TestClient(app)

    res = client.post("/api/upload", files={"file": ("dungeon_a.pdf", pdf_a.read_bytes(), "application/pdf")})
    assert res.status_code == 200
    pre_player = (tmp_path / "srv_scrub" / "player_map.png").read_bytes()

    # Draw a black stray mark on player_map.png to verify scrub brush removes it and undo restores it
    pm_arr = np.array(Image.open(tmp_path / "srv_scrub" / "player_map.png").convert("RGB"), dtype=np.uint8)
    pm_arr[200:216, 200:216] = (15, 15, 15)
    Image.fromarray(pm_arr).save(tmp_path / "srv_scrub" / "player_map.png")
    marked_bytes = (tmp_path / "srv_scrub" / "player_map.png").read_bytes()

    scrub_res = client.post("/api/scrub", json={"strokes": [[208, 208, 14]]})
    assert scrub_res.status_code == 200
    s_body = scrub_res.json()
    assert s_body["scrub_undo_depth"] == 1
    assert s_body["inpaint_method"] == "telea"
    scrubbed_arr = np.asarray(Image.open(tmp_path / "srv_scrub" / "player_map.png").convert("RGB"), dtype=np.uint8)
    assert scrubbed_arr[204:212, 204:212].min() > 140

    undo_res = client.post("/api/scrub/undo")
    assert undo_res.status_code == 200
    assert undo_res.json()["scrub_undo_depth"] == 0
    assert (tmp_path / "srv_scrub" / "player_map.png").read_bytes() == marked_bytes
    assert len(pre_player) > 0

    # Verify /api/process respects runtime use_ai=False when omitted
    proc_res = client.post("/api/process", json={"wall_threshold": 95})
    assert proc_res.status_code == 200
    assert proc_res.json()["ocr_engine"] == "pymupdf"

    # Upload a smaller 1-room PDF and confirm stale Room markdown files from dungeon_a were cleaned
    map_rgb, _ = build_synthetic_dungeon_map(1024, 64)
    m_png = tmp_path / "small_map.png"
    Image.fromarray(map_rgb).save(m_png)
    pdf_b = tmp_path / "dungeon_b.pdf"
    doc_b = fitz.open()
    p0 = doc_b.new_page(width=612, height=792)
    p0.insert_image(fitz.Rect(56, 56, 556, 556), filename=str(m_png))
    p0.insert_text((60, 620), "1. Solo Antechamber", fontsize=12, fontname="hebo")
    doc_b.save(str(pdf_b))
    doc_b.close()

    res_b = client.post("/api/upload", files={"file": ("dungeon_b.pdf", pdf_b.read_bytes(), "application/pdf")})
    assert res_b.status_code == 200
    room_files = [p.name for p in (tmp_path / "srv_scrub" / "obsidian" / "Rooms").glob("*.md")]
    assert room_files == ["1 - Solo Antechamber.md"]

    # PUT /api/state rejects malformed pin records cleanly instead of corrupting state
    bad_state = client.put("/api/state", json={"pins": [{"label": "1"}]})
    assert bad_state.status_code == 400
    # Artifacts carry Cache-Control: no-store so re-downloads after live edits are never stale
    dl_dd2 = client.get("/api/download/dd2vtt")
    assert dl_dd2.status_code == 200 and dl_dd2.headers.get("cache-control") == "no-store"
    # Scrub then reprocess resets scrub_undo_depth cleanly
    client.post("/api/scrub", json={"strokes": [[200, 200, 12]]})
    assert client.post("/api/process", json={"wall_threshold": 95}).json()["scrub_undo_depth"] == 0


def test_inline_headings_metadata_title_and_secret_wall_split(tmp_path: Path) -> None:
    """Verify inline headings, generator metadata filtering, duplicate room stems, and bounds checks."""
    inline_pdf = tmp_path / "inline_rooms.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_textbox(
        fitz.Rect(48, 72, 540, 180),
        "1. Whispering Entry. Cold wind sweeps through the arched portico.",
        fontsize=11,
        fontname="helv",
    )
    pg.insert_textbox(
        fitz.Rect(48, 200, 540, 290),
        "2A. Guard Alcove. Two rusted halberds lean against cracked sandstone.",
        fontsize=11,
        fontname="helv",
    )
    doc.set_metadata({"title": "Vault of Echoes"})
    doc.save(str(inline_pdf))
    doc.close()

    adv = parse_rooms(inline_pdf, ocr_mode="pymupdf")
    assert adv.title == "Vault of Echoes"
    assert [(r.room_id, r.title) for r in adv.rooms] == [("1", "Whispering Entry"), ("2A", "Guard Alcove")]
    assert any("arched portico" in p for p in adv.rooms[0].body)

    # Generic word-processor metadata titles should NOT clobber filename fallback
    gen_pdf = tmp_path / "crypt_delve.pdf"
    doc_g = fitz.open()
    pg_g = doc_g.new_page(width=612, height=792)
    pg_g.insert_text((48, 72), "1. Entry", fontsize=12, fontname="hebo")
    pg_g.insert_text((48, 120), "1. Entry", fontsize=12, fontname="hebo")
    doc_g.set_metadata({"title": "Microsoft Word - crypt_delve.docx"})
    doc_g.save(str(gen_pdf))
    doc_g.close()
    adv_g = parse_rooms(gen_pdf, ocr_mode="pymupdf")
    assert adv_g.title == "Crypt Delve"

    # Parameter bounds validation raises DelveForgeError cleanly
    with pytest.raises(DelveForgeError):
        run_build(inline_pdf, tmp_path / "bad_dpi", dpi=10, use_ai=False)

    # Solid wall segments never occlude secret portal centers
    map_rgb, _ = build_synthetic_dungeon_map(1024, 64)
    _, pins, _, _ = scrub_map(map_rgb, rooms=[RoomEntry(room_id="S1", heading="S1. Secret", title="Secret")])
    walls, portals, _, _ = trace_walls_and_portals(map_rgb, pins=pins)
    secret_portals = [p for p in portals if p.secret]
    assert secret_portals
    sp = secret_portals[0]
    cx, cy = sp.center
    # No solid wall segment should run directly through the secret door center
    for wseg in walls:
        dx, dy = wseg.x1 - wseg.x0, wseg.y1 - wseg.y0
        ln = math.hypot(dx, dy)
        if ln <= 1e-3:
            continue
        t = ((cx - wseg.x0) * dx + (cy - wseg.y0) * dy) / (ln * ln)
        perp = abs((cx - wseg.x0) * (-dy / ln) + (cy - wseg.y0) * (dx / ln))
        assert not (0.05 < t < 0.95 and perp < 2.0), f"Solid wall {wseg} still blocks secret portal {sp}"

    # Verify duplicate room headings don't overwrite each other in Obsidian vault exports
    from delveforge.exporters import export_obsidian_vault
    dup_obs = tmp_path / "dup_obs"
    export_obsidian_vault(dup_obs, adv_g.title, map_rgb, map_rgb, adv_g, [])
    dup_mds = sorted(p.name for p in (dup_obs / "Rooms").glob("*.md"))
    assert dup_mds == ["1 - Entry.md", "1 - Entry_2.md"]
