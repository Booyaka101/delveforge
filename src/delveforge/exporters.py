"""Exporters for Universal VTT (.dd2vtt), Foundry VTT module (.zip), and Obsidian Markdown vaults."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .models import AdventureData, GridInfo, MapPin, Portal, RoomEntry, RoomPolygon, WallSegment
from .wall_trace import build_dd2vtt_payload


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "adventure"


def _foundry_id(seed: str) -> str:
    """Return a deterministic 16-character alphanumeric Foundry Document _id."""
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return digest[:16]


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:80] or "Untitled"


def _png_bytes(image_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _markdown_table_to_html(md: str) -> str:
    stripped = md.strip()
    if stripped.startswith("<table"):
        return stripped
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[0].startswith("|"):
        rows: list[list[str]] = []
        for idx, ln in enumerate(lines):
            if idx == 1 and re.fullmatch(r"[\|\s:\-]+", ln):
                continue
            cells = [html.escape(c.strip()) for c in ln.strip("|").split("|")]
            rows.append(cells)
        if rows:
            head = "".join(f"<th>{c}</th>" for c in rows[0])
            body_html = "".join(
                "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:]
            )
            return f"<table><thead><tr>{head}</tr></thead><tbody>{body_html}</tbody></table>"
    return f"<pre>{html.escape(stripped)}</pre>"


def _room_to_foundry_html(room: RoomEntry) -> str:
    parts: list[str] = []
    for ra in room.read_aloud:
        parts.append(f"<blockquote><p>{html.escape(ra).replace(chr(10), '<br/>')}</p></blockquote>")
    for para in room.body:
        parts.append(f"<p>{html.escape(para).replace(chr(10), '<br/>')}</p>")
    for tbl in room.statblocks:
        parts.append(_markdown_table_to_html(tbl))
    if not parts:
        parts.append(f"<p><em>Room {html.escape(room.room_id)}: {html.escape(room.title)}</em></p>")
    return "\n".join(parts)


def export_dd2vtt(
    out_path: str | Path,
    image_rgb: np.ndarray,
    walls: list[WallSegment],
    portals: list[Portal],
    grid_info: GridInfo,
    room_polygons: list[RoomPolygon] | None = None,
) -> Path:
    """Write a Universal VTT (.dd2vtt) JSON file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_dd2vtt_payload(
        image_rgb,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def _foundry_importer_script(module_id: str, title: str) -> str:
    return f"""// DelveForge Foundry VTT v11-v14 World Importer
const MODULE_ID = {json.dumps(module_id)};
const MODULE_TITLE = {json.dumps(title)};

async function importDelveForgeModule() {{
  const journalsRes = await fetch(`modules/${{MODULE_ID}}/packs/journals.json`);
  const scenesRes = await fetch(`modules/${{MODULE_ID}}/packs/scenes.json`);
  if (!journalsRes.ok || !scenesRes.ok) {{
    ui.notifications?.error(`DelveForge: failed to load pack JSON for ${{MODULE_TITLE}}.`);
    return;
  }}
  const journalsData = await journalsRes.json();
  const scenesData = await scenesRes.json();

  const missingJournals = journalsData.filter((j) => !game.journal.get(j._id));
  if (missingJournals.length) {{
    await JournalEntry.createDocuments(missingJournals, {{ keepId: true }});
  }}

  const gen = game.release?.generation ?? 12;
  const normalizedScenes = scenesData.map((sc) => {{
    const copy = foundry.utils.deepClone(sc);
    if (gen < 12 && typeof copy.grid === "object") {{
      copy.gridType = copy.grid.type ?? 1;
      copy.gridDistance = copy.grid.distance ?? 5;
      copy.gridUnits = copy.grid.units ?? "ft";
      copy.grid = copy.grid.size ?? 64;
    }}
    return copy;
  }});

  const missingScenes = normalizedScenes.filter((s) => !game.scenes.get(s._id));
  if (missingScenes.length) {{
    await Scene.createDocuments(missingScenes, {{ keepId: true }});
  }}

  ui.notifications?.info(`DelveForge: imported ${{MODULE_TITLE}} (${{journalsData.length}} journals, ${{scenesData.length}} scene).`);
}}

Hooks.on("renderSceneDirectory", (_app, html) => {{
  if (!game.user?.isGM) return;
  const root = html instanceof HTMLElement ? html : html[0];
  if (!root || root.querySelector(`[data-delveforge-import="${{MODULE_ID}}"]`)) return;
  const headerActions = root.querySelector(".header-actions");
  if (!headerActions) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.dataset.delveforgeImport = MODULE_ID;
  const icon = document.createElement("i");
  icon.className = "fas fa-dungeon";
  btn.appendChild(icon);
  btn.appendChild(document.createTextNode(` Import ${{MODULE_TITLE}}`));
  btn.addEventListener("click", () => importDelveForgeModule());
  headerActions.appendChild(btn);
}});
"""


def build_foundry_data(
    title: str,
    image_rgb: np.ndarray,
    rooms: list[RoomEntry],
    pins: list[MapPin],
    walls: list[WallSegment],
    portals: list[Portal],
    grid_info: GridInfo,
    *,
    room_polygons: list[RoomPolygon] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build module.json, JournalEntry list, and Scene list compatible with Foundry v11-v14."""
    mod_id = f"delveforge-{_slugify(title)}"
    h, w = image_rgb.shape[:2]
    ppg = max(16, int(grid_info.pixels_per_grid))

    journals: list[dict[str, Any]] = []
    room_to_journal: dict[str, tuple[str, str]] = {}

    for idx, room in enumerate(rooms):
        jid = room.entry_id if len(room.entry_id) == 16 else _foundry_id(f"{mod_id}:journal:{room.room_id}:{idx}")
        pid = _foundry_id(f"{jid}:page:0")
        room.entry_id = jid
        room_to_journal[room.room_id.upper()] = (jid, pid)
        journals.append(
            {
                "_id": jid,
                "name": room.heading or f"{room.room_id}. {room.title}",
                "ownership": {"default": 0},
                "pages": [
                    {
                        "_id": pid,
                        "name": room.title or room.heading,
                        "type": "text",
                        "title": {"show": True, "level": 1},
                        "text": {"content": _room_to_foundry_html(room), "format": 1},
                        "sort": 0,
                    }
                ],
                "flags": {"delveforge": {"roomId": room.room_id}},
            }
        )

    def _foundry_wall_doc(seed: str, x0: float, y0: float, x1: float, y1: float, door: int, ds: int) -> dict[str, Any]:
        return {
            "_id": _foundry_id(seed),
            "c": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "move": 20,
            "sense": 20,
            "sound": 20,
            "light": 20,
            "sight": 20,
            "door": door,
            "ds": ds,
            "dir": 0,
            "flags": {},
        }

    foundry_walls: list[dict[str, Any]] = [
        _foundry_wall_doc(
            f"{mod_id}:wall:{idx}:{wall.x0}:{wall.y0}:{wall.x1}:{wall.y1}",
            wall.x0,
            wall.y0,
            wall.x1,
            wall.y1,
            int(wall.door),
            int(wall.ds),
        )
        for idx, wall in enumerate(walls)
    ] + [
        _foundry_wall_doc(
            f"{mod_id}:portal:{idx}:{portal.x0}:{portal.y0}:{portal.x1}:{portal.y1}",
            portal.x0,
            portal.y0,
            portal.x1,
            portal.y1,
            2 if portal.secret else 1,
            2 if portal.locked else (0 if portal.closed else 1),
        )
        for idx, portal in enumerate(portals)
    ]

    foundry_notes: list[dict[str, Any]] = []
    for idx, pin in enumerate(pins):
        key = pin.room_id.upper()
        jid, pid = room_to_journal.get(key, (pin.entry_id, ""))
        if jid and not pid:
            pid = _foundry_id(f"{jid}:page:0")
        if jid:
            pin.entry_id = jid
        # Only emit Notes that have a room/journal target or explicit map pin
        note_label = f"{pin.label}. {pin.title}".strip(". ") if pin.title else pin.label
        foundry_notes.append(
            {
                "_id": _foundry_id(f"{mod_id}:note:{idx}:{pin.label}:{pin.x}:{pin.y}"),
                "entryId": jid or None,
                "pageId": pid or None,
                "x": round(float(pin.x), 2),
                "y": round(float(pin.y), 2),
                "text": note_label,
                "icon": "icons/svg/book.svg",
                "texture": {"src": "icons/svg/book.svg", "tint": "#ffffff"},
                "iconSize": 40,
                "fontFamily": "Signika",
                "fontSize": 24,
                "textAnchor": 1,
                "textColor": "#ffffff",
                "global": False,
                "flags": {"delveforge": {"pinId": pin.pin_id, "kind": pin.kind, "roomId": pin.room_id}},
            }
        )

    foundry_lights: list[dict[str, Any]] = []
    foundry_regions: list[dict[str, Any]] = []
    for p_idx, poly in enumerate(room_polygons or []):
        flat_pts: list[float] = []
        for vx, vy in poly.vertices:
            flat_pts.extend([round(float(vx), 2), round(float(vy), 2)])
        region_name = f"Room {poly.room_id}" if poly.room_id else f"Region {p_idx + 1}"
        foundry_regions.append(
            {
                "_id": _foundry_id(f"{mod_id}:region:{poly.polygon_id}:{p_idx}"),
                "name": region_name,
                "color": "#4f8ef7",
                "shapes": [
                    {
                        "type": "polygon",
                        "points": flat_pts,
                        "hole": False,
                    }
                ],
                "elevation": {"bottom": None, "top": None},
                "behaviors": [],
                "visibility": 0,
                "locked": False,
                "flags": {
                    "delveforge": {
                        "polygonId": poly.polygon_id,
                        "roomId": poly.room_id,
                        "adjacentRooms": list(poly.adjacent_room_ids),
                        "locked": poly.locked,
                        "lockDc": poly.lock_dc,
                        "traps": [t.to_dict() for t in poly.traps],
                    }
                },
            }
        )
        for lt in poly.lights:
            foundry_lights.append(
                {
                    "_id": _foundry_id(f"{mod_id}:light:{lt.light_id}:{lt.x}:{lt.y}"),
                    "x": round(float(lt.x), 2),
                    "y": round(float(lt.y), 2),
                    "elevation": 0,
                    "rotation": 0,
                    "walls": True,
                    "vision": False,
                    "hidden": False,
                    "config": {
                        "alpha": 0.5,
                        "angle": 360,
                        "bright": round(float(lt.bright), 2),
                        "dim": round(float(lt.dim), 2),
                        "color": lt.color,
                        "coloration": 1,
                        "attenuation": 0.5,
                        "luminosity": 0.5,
                        "animation": {
                            "type": lt.animation_type or None,
                            "speed": 5,
                            "intensity": 5,
                            "reverse": False,
                        },
                    },
                    "flags": {
                        "delveforge": {
                            "roomId": lt.room_id,
                            "sourceText": lt.source_text,
                        }
                    },
                }
            )

    scene_id = _foundry_id(f"{mod_id}:scene:main")
    scene = {
        "_id": scene_id,
        "name": title,
        "active": False,
        "navigation": True,
        "width": int(w),
        "height": int(h),
        "padding": 0.0,
        "background": {"src": f"modules/{mod_id}/assets/player_map.png"},
        "grid": {
            "type": 2 if grid_info.grid_type == "hex" else 1,
            "size": ppg,
            "distance": 5,
            "units": "ft",
        },
        "tokenVision": True,
        "fog": {"exploration": True},
        "walls": foundry_walls,
        "notes": foundry_notes,
        "tokens": [],
        "lights": foundry_lights,
        "sounds": [],
        "templates": [],
        "drawings": [],
        "tiles": [],
        "regions": foundry_regions,
    }

    module_manifest = {
        "id": mod_id,
        "title": f"{title} (DelveForge)",
        "description": "Spoiler-free player map, walls, doors, and room journal pins generated by DelveForge.",
        "version": __version__,
        "authors": [{"name": "DelveForge"}],
        "compatibility": {
            "minimum": "11",
            "verified": "14",
            "maximum": "14",
        },
        "esmodules": ["scripts/delveforge-import.mjs"],
        "packs": [
            {
                "name": "scenes",
                "label": f"{title} Scenes",
                "path": "packs/scenes.json",
                "type": "Scene",
                "ownership": {"PLAYER": "OBSERVER", "ASSISTANT": "OWNER"},
            },
            {
                "name": "journals",
                "label": f"{title} Journals",
                "path": "packs/journals.json",
                "type": "JournalEntry",
                "ownership": {"PLAYER": "OBSERVER", "ASSISTANT": "OWNER"},
            },
        ],
    }
    return module_manifest, journals, [scene]


def export_foundry_module(
    zip_path: str | Path,
    title: str,
    player_rgb: np.ndarray,
    dm_rgb: np.ndarray,
    rooms: list[RoomEntry],
    pins: list[MapPin],
    walls: list[WallSegment],
    portals: list[Portal],
    grid_info: GridInfo,
    *,
    room_polygons: list[RoomPolygon] | None = None,
) -> Path:
    """Package a Foundry VTT v11-v14 compatible module zip with module.json, packs JSON, assets, and importer."""
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest, journals, scenes = build_foundry_data(
        title,
        player_rgb,
        rooms,
        pins,
        walls,
        portals,
        grid_info,
        room_polygons=room_polygons,
    )
    mod_id = manifest["id"]

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("module.json", json.dumps(manifest, indent=2))
        zf.writestr("packs/journals.json", json.dumps(journals, indent=2))
        zf.writestr("packs/scenes.json", json.dumps(scenes, indent=2))
        zf.writestr("scripts/delveforge-import.mjs", _foundry_importer_script(mod_id, title))
        zf.writestr("assets/player_map.png", _png_bytes(player_rgb))
        zf.writestr("assets/dm_map.png", _png_bytes(dm_rgb))
    return target


def export_obsidian_vault(
    vault_dir: str | Path,
    title: str,
    player_rgb: np.ndarray,
    dm_rgb: np.ndarray,
    adventure: AdventureData,
    pins: list[MapPin],
    room_polygons: list[RoomPolygon] | None = None,
) -> Path:
    """Export an Obsidian Markdown vault with room notes, topology links, callouts, tables, and map assets."""
    root = Path(vault_dir)
    rooms_dir = root / "Rooms"
    assets_dir = root / "assets"
    rooms_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    for stale_md in rooms_dir.glob("*.md"):
        stale_md.unlink(missing_ok=True)

    (assets_dir / "player_map.png").write_bytes(_png_bytes(player_rgb))
    (assets_dir / "dm_map.png").write_bytes(_png_bytes(dm_rgb))

    pin_by_room = {p.room_id.upper(): p for p in pins}
    room_meta: list[tuple[RoomEntry, str]] = []
    room_links: list[str] = []
    meta_by_id: dict[str, tuple[str, str]] = {}
    seen_stems: set[str] = set()

    for idx, room in enumerate(adventure.rooms):
        base_stem = _safe_filename(f"{room.room_id} - {room.title}")
        note_stem = base_stem if base_stem.lower() not in seen_stems else f"{base_stem}_{idx + 1}"
        seen_stems.add(note_stem.lower())
        room_meta.append((room, note_stem))
        room_links.append(f"- [[Rooms/{note_stem}|{room.heading}]]")
        meta_by_id.setdefault(room.room_id.strip().upper(), (note_stem, room.heading))

    polys_by_room: dict[str, list[RoomPolygon]] = {}
    for poly in room_polygons or []:
        rid_key = poly.room_id.strip().upper()
        if rid_key:
            polys_by_room.setdefault(rid_key, []).append(poly)

    for room, note_stem in room_meta:
        note_path = rooms_dir / f"{note_stem}.md"
        pin = pin_by_room.get(room.room_id.upper())
        lines = [
            "---",
            f"room_id: {json.dumps(room.room_id)}",
            f"title: {json.dumps(room.title)}",
            f"map_x: {pin.x if pin else 0}",
            f"map_y: {pin.y if pin else 0}",
            "tags: [delveforge, room]",
            "---",
            "",
            f"# {room.heading}",
            "",
        ]
        for ra in room.read_aloud:
            lines.append("> [!quote] Read Aloud")
            for ln in ra.splitlines():
                lines.append(f"> {ln}")
            lines.append("")
        for para in room.body:
            lines.append(para)
            lines.append("")
        for tbl in room.statblocks:
            lines.append("## Statblock / Table")
            lines.append("")
            lines.append(tbl)
            lines.append("")

        matched_polys = polys_by_room.get(room.room_id.strip().upper(), [])
        if matched_polys:
            adj_links: list[str] = []
            seen_adj: set[str] = set()
            lights_lines: list[str] = []
            lock_notes: list[str] = []
            traps_list = []
            rid_key = room.room_id.strip().upper()

            for poly in matched_polys:
                for adj_id in poly.adjacent_room_ids:
                    adj_key = adj_id.strip().upper()
                    if not adj_key or adj_key == rid_key or adj_key in seen_adj:
                        continue
                    seen_adj.add(adj_key)
                    target_meta = meta_by_id.get(adj_key)
                    if target_meta is not None:
                        t_stem, t_heading = target_meta
                        adj_links.append(f"- [[Rooms/{t_stem}|{t_heading}]]")
                    elif not adj_id.startswith("poly_"):
                        adj_links.append(f"- Room {adj_id}")
                for lt in poly.lights:
                    label = " ".join((lt.source_text or lt.animation_type or "Light source").split())
                    lights_lines.append(f"- {label} ({lt.bright:g} ft bright / {lt.dim:g} ft dim)")
                if poly.locked:
                    lock_txt = f"Locked door (DC {poly.lock_dc})" if poly.lock_dc is not None else "Locked door"
                    if lock_txt not in lock_notes:
                        lock_notes.append(lock_txt)
                traps_list.extend(poly.traps)

            if adj_links:
                lines.extend(["## Adjacent Rooms", "", *adj_links, ""])
            if lights_lines:
                lines.extend(["## Lighting", "", *lights_lines, ""])
            if lock_notes:
                lines.extend(["## Locked Entry", "", *[f"- {ln}" for ln in lock_notes], ""])
            if traps_list:
                lines.extend(["## Traps", ""])
                for trap in traps_list:
                    lines.append(f"> [!warning] Trap: {trap.name}" if trap.name else "> [!warning] Trap")
                    meta_parts: list[str] = []
                    if trap.dc is not None:
                        meta_parts.append(f"DC {trap.dc}")
                    if trap.damage:
                        meta_parts.append(trap.damage)
                    if meta_parts:
                        lines.append(f"> {' · '.join(meta_parts)}")
                    if trap.description and trap.description.strip().lower() != trap.name.strip().lower():
                        for d_ln in trap.description.splitlines():
                            lines.append(f"> {d_ln}")
                    lines.append("")

        lines.append("Back to [[00 - Overview]]")
        note_path.write_text("\n".join(lines), encoding="utf-8")

    overview_lines = [
        f"# {title}",
        "",
        "![[assets/player_map.png]]",
        "",
    ]
    if adventure.overview:
        overview_lines.append("## Overview")
        overview_lines.append("")
        for blk in adventure.overview:
            overview_lines.append(blk.text)
            overview_lines.append("")

    overview_lines.append("## Room Key")
    overview_lines.append("")
    overview_lines.extend(room_links or ["_No numbered room headings parsed._"])
    overview_lines.extend(
        [
            "",
            "> [!note]- DM Keyed Map",
            "> ![[assets/dm_map.png]]",
            "",
        ]
    )
    (root / "00 - Overview.md").write_text("\n".join(overview_lines), encoding="utf-8")
    (root / "delveforge_pins.json").write_text(
        json.dumps([p.to_dict() for p in pins], indent=2), encoding="utf-8"
    )
    return root
