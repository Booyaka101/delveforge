"""Planar room polygonization, spatial pin/portal linking, and prose feature extraction."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from .models import MapPin, Portal, RoomEntry, RoomLight, RoomPolygon, RoomTrap, WallSegment

TopologyBackend = Literal["auto", "shapely", "pure"]

_LOCK_PATTERN = re.compile(
    r"(?P<ctx>[^.!?\n]{0,60}\b(?:locked|barred|bolted|padlocked|sealed)\b[^.!?\n]{0,60})",
    re.IGNORECASE,
)
_LOCK_DOOR_HINT_RE = re.compile(
    r"\b(?:door|doorway|gate|portal|entrance|exit|hatch|portcullis|archway|passage|slab)\b",
    re.IGNORECASE,
)
_DC_RE = re.compile(r"\bDC\s*(\d{1,2})\b", re.IGNORECASE)
_DIRECTION_RE = re.compile(r"\b(north|south|east|west)\w*\b", re.IGNORECASE)
_DAMAGE_RE = re.compile(
    r"\b(\d+d\d+(?:\s*[+-]\s*\d+)?(?:\s+[a-z]+)?\s+damage)\b",
    re.IGNORECASE,
)

_LIGHT_SPECS: list[tuple[re.Pattern[str], float, float, str, str]] = [
    (re.compile(r"\b(?:brazier|firepit|campfire|fireplace|bonfire)s?\b", re.IGNORECASE), 25.0, 50.0, "#ff9340", "flame"),
    (re.compile(r"\b(?:torch|torches|sconce|sconces|flaming)\b", re.IGNORECASE), 20.0, 40.0, "#ffad5c", "torch"),
    (re.compile(r"\b(?:lantern|lanterns|lamp|lamps|oil lamp)s?\b", re.IGNORECASE), 30.0, 60.0, "#ffd28a", "flame"),
    (re.compile(r"\b(?:candle|candles|candelabra|taper)s?\b", re.IGNORECASE), 5.0, 10.0, "#ffe0a8", "torch"),
    (
        re.compile(r"\b(?:glowing|phosphorescent|bioluminescent|luminous|radiant|continual flame)\b", re.IGNORECASE),
        15.0,
        30.0,
        "#78e0ff",
        "pulse",
    ),
]

_TRAP_RE = re.compile(
    r"\b(?P<name>(?:pit|poison\s+dart|dart|scythe|spike|needle|gas|blade|fire|arrow|crushing|collapsing|rune|glyph)\s+trap|"
    r"pressure\s+plate|tripwire|glyph\s+of\s+warding|swinging\s+blade|trapped\s+[a-z]+)\b",
    re.IGNORECASE,
)


def _point_in_polygon(px: float, py: float, vertices: list[tuple[float, float]]) -> bool:
    """Standard ray-casting point-in-polygon check (inclusive of boundary)."""
    n = len(vertices)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = vertices[i]
        xj, yj = vertices[j]
        # Boundary check within tight tolerance
        if _point_to_segment_dist(px, py, xj, yj, xi, yi) <= 1e-6:
            return True
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_to_segment_dist(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _signed_polygon_area(vertices: list[tuple[float, float]]) -> float:
    """Return signed shoelace area (positive for CCW in standard Cartesian coords)."""
    n = len(vertices)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x0, y0 = vertices[i]
        x1, y1 = vertices[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _polygon_bbox(vertices: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in vertices]
    ys = [p[1] for p in vertices]
    return (min(xs), min(ys), max(xs), max(ys))


def _interior_point_pure(vertices: list[tuple[float, float]]) -> tuple[float, float]:
    """Return a point guaranteed to lie strictly inside a simple polygon."""
    n = len(vertices)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = vertices[i]
        x1, y1 = vertices[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) > 1e-6:
        gx, gy = cx / (3.0 * area2), cy / (3.0 * area2)
        if _point_in_polygon(gx, gy, vertices):
            return (gx, gy)

    # Horizontal scanline fallback through bbox midpoint for concave/L-shaped rooms
    x0, y0, x1, y1 = _polygon_bbox(vertices)
    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
        sy = y0 + (y1 - y0) * frac
        xs_cross: list[float] = []
        for i in range(n):
            ax, ay = vertices[i]
            bx, by = vertices[(i + 1) % n]
            if (ay <= sy < by) or (by <= sy < ay):
                t = (sy - ay) / (by - ay)
                xs_cross.append(ax + t * (bx - ax))
        xs_cross.sort()
        if len(xs_cross) >= 2:
            best_mid = max(
                ((xs_cross[k + 1] - xs_cross[k], 0.5 * (xs_cross[k] + xs_cross[k + 1])) for k in range(0, len(xs_cross) - 1, 2)),
                default=(0.0, 0.5 * (x0 + x1)),
            )[1]
            return (best_mid, sy)
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def _snap_segments(
    raw_segments: list[tuple[float, float, float, float]],
    snap_tol: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Cluster nearby endpoints and snap endpoint-to-segment T-junctions within snap_tol."""
    if not raw_segments:
        return []

    # Step 1: Greedy endpoint clustering
    clusters: list[list[tuple[float, float]]] = []
    centers: list[tuple[float, float]] = []

    def _assign_point(pt: tuple[float, float]) -> int:
        px, py = pt
        best_idx = -1
        best_d = snap_tol
        for idx, (cx, cy) in enumerate(centers):
            d = math.hypot(px - cx, py - cy)
            if d <= best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(pt)
            pts = clusters[best_idx]
            centers[best_idx] = (
                sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts),
            )
            return best_idx
        clusters.append([pt])
        centers.append(pt)
        return len(centers) - 1

    indexed: list[tuple[int, int]] = []
    for x0, y0, x1, y1 in raw_segments:
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            continue
        if math.hypot(x1 - x0, y1 - y0) < 1e-3:
            continue
        u = _assign_point((x0, y0))
        v = _assign_point((x1, y1))
        if u != v:
            indexed.append((u, v))

    # Step 2: Snap endpoints that nearly touch another segment's interior (T-junction closure)
    snapped: list[tuple[tuple[float, float], tuple[float, float]]] = [
        (centers[u], centers[v]) for u, v in indexed
    ]
    if snap_tol <= 0.0:
        return snapped

    adj_centers = list(centers)
    for idx, (px, py) in enumerate(adj_centers):
        best_proj: tuple[float, float] | None = None
        best_d = snap_tol
        for u, v in indexed:
            if idx == u or idx == v:
                continue
            ax, ay = adj_centers[u]
            bx, by = adj_centers[v]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-6:
                continue
            t = ((px - ax) * dx + (py - ay) * dy) / l2
            if not (0.02 < t < 0.98):
                continue
            qx, qy = ax + t * dx, ay + t * dy
            d = math.hypot(px - qx, py - qy)
            if d < best_d:
                best_d = d
                best_proj = (qx, qy)
        if best_proj is not None:
            adj_centers[idx] = best_proj

    out: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for u, v in indexed:
        p0, p1 = adj_centers[u], adj_centers[v]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 1.0:
            out.append((p0, p1))
    return out


def _segment_intersection(
    a0: tuple[float, float],
    a1: tuple[float, float],
    b0: tuple[float, float],
    b1: tuple[float, float],
    eps: float = 1e-6,
) -> tuple[float, float] | None:
    """Return intersection point of two segments if they cross or touch at a single point."""
    ax, ay = a1[0] - a0[0], a1[1] - a0[1]
    bx, by = b1[0] - b0[0], b1[1] - b0[1]
    denom = ax * by - ay * bx
    if abs(denom) <= 1e-9:
        return None
    cx, cy = b0[0] - a0[0], b0[1] - a0[1]
    t = (cx * by - cy * bx) / denom
    u = (cx * ay - cy * ax) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        t_clamped = max(0.0, min(1.0, t))
        return (a0[0] + t_clamped * ax, a0[1] + t_clamped * ay)
    return None


def _polygonize_pure(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    min_area_px: float,
    max_area_px: float | None,
) -> list[tuple[list[tuple[float, float]], float, tuple[float, float]]]:
    """Pure-Python planar straight-line graph minimal face extraction (Shapely fallback)."""
    # 1. Split every segment at all intersections and T-junction vertices
    split_params: list[list[float]] = [[0.0, 1.0] for _ in segments]
    n = len(segments)
    for i in range(n):
        a0, a1 = segments[i]
        adx, ady = a1[0] - a0[0], a1[1] - a0[1]
        al2 = adx * adx + ady * ady
        if al2 <= 1e-9:
            continue
        for j in range(i + 1, n):
            b0, b1 = segments[j]
            bdx, bdy = b1[0] - b0[0], b1[1] - b0[1]
            bl2 = bdx * bdx + bdy * bdy
            if bl2 <= 1e-9:
                continue
            inter = _segment_intersection(a0, a1, b0, b1)
            if inter is not None:
                ti = ((inter[0] - a0[0]) * adx + (inter[1] - a0[1]) * ady) / al2
                tj = ((inter[0] - b0[0]) * bdx + (inter[1] - b0[1]) * bdy) / bl2
                if 1e-4 < ti < 1.0 - 1e-4:
                    split_params[i].append(ti)
                if 1e-4 < tj < 1.0 - 1e-4:
                    split_params[j].append(tj)
            # Also handle T-junctions where an endpoint lies on the other segment
            for pt in (b0, b1):
                if _point_to_segment_dist(pt[0], pt[1], a0[0], a0[1], a1[0], a1[1]) <= 1e-2:
                    ti = ((pt[0] - a0[0]) * adx + (pt[1] - a0[1]) * ady) / al2
                    if 1e-4 < ti < 1.0 - 1e-4:
                        split_params[i].append(ti)
            for pt in (a0, a1):
                if _point_to_segment_dist(pt[0], pt[1], b0[0], b0[1], b1[0], b1[1]) <= 1e-2:
                    tj = ((pt[0] - b0[0]) * bdx + (pt[1] - b0[1]) * bdy) / bl2
                    if 1e-4 < tj < 1.0 - 1e-4:
                        split_params[j].append(tj)

    def _qpt(pt: tuple[float, float]) -> tuple[float, float]:
        return (round(pt[0], 2), round(pt[1], 2))

    # 2. Build undirected planar edge set and prune degree-1 dangling twigs
    adj: dict[tuple[float, float], set[tuple[float, float]]] = {}
    for (p0, p1), params in zip(segments, split_params, strict=True):
        params_sorted = sorted(params)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        for k in range(len(params_sorted) - 1):
            t0, t1 = params_sorted[k], params_sorted[k + 1]
            if t1 - t0 < 1e-5:
                continue
            u = _qpt((p0[0] + t0 * dx, p0[1] + t0 * dy))
            v = _qpt((p0[0] + t1 * dx, p0[1] + t1 * dy))
            if u == v:
                continue
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    # Iteratively prune degree-1 vertices (dead-end spurs cannot bound a face)
    queue = [v for v, nbs in adj.items() if len(nbs) <= 1]
    while queue:
        v = queue.pop()
        nbs = adj.pop(v, set())
        for nb in nbs:
            if nb in adj:
                adj[nb].discard(v)
                if len(adj[nb]) <= 1:
                    queue.append(nb)

    # 3. Sort neighbors CCW around each vertex and trace minimal bounded faces
    ordered_nbs: dict[tuple[float, float], list[tuple[float, float]]] = {
        v: sorted(nbs, key=lambda nb: math.atan2(nb[1] - v[1], nb[0] - v[0]))
        for v, nbs in adj.items()
        if len(nbs) >= 2
    }

    visited: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    faces: list[tuple[list[tuple[float, float]], float, tuple[float, float]]] = []
    seen_cycles: set[tuple[tuple[float, float], ...]] = set()

    for u, nbs in ordered_nbs.items():
        for v in nbs:
            if (u, v) in visited:
                continue
            cycle: list[tuple[float, float]] = [u]
            curr_u, curr_v = u, v
            valid = True
            for _ in range(len(ordered_nbs) * 4 + 16):
                visited.add((curr_u, curr_v))
                if curr_v == u:
                    break
                cycle.append(curr_v)
                cand_nbs = ordered_nbs.get(curr_v)
                if not cand_nbs or curr_u not in cand_nbs:
                    valid = False
                    break
                # Sharpest CCW turn (previous neighbor in CCW order = next CW neighbor)
                idx_back = cand_nbs.index(curr_u)
                nxt = cand_nbs[(idx_back - 1) % len(cand_nbs)]
                curr_u, curr_v = curr_v, nxt
                if (curr_u, curr_v) in visited and curr_v != u:
                    valid = False
                    break
            else:
                valid = False

            if not valid or len(cycle) < 3:
                continue
            signed = _signed_polygon_area(cycle)
            # In our half-edge turn convention, bounded interior faces have positive signed area
            if signed <= min_area_px:
                continue
            if max_area_px is not None and signed > max_area_px:
                continue
            # Canonical cycle key to prevent duplicates
            min_i = min(range(len(cycle)), key=lambda i: cycle[i])
            canon = tuple(cycle[min_i:] + cycle[:min_i])
            if canon in seen_cycles:
                continue
            seen_cycles.add(canon)
            faces.append((cycle, float(signed), _interior_point_pure(cycle)))

    return faces


def _polygonize_shapely(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    min_area_px: float,
    max_area_px: float | None,
) -> list[tuple[list[tuple[float, float]], float, tuple[float, float]]]:
    """Use shapely.ops.unary_union + shapely.ops.polygonize for robust planar face extraction."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union

    lines = [LineString([p0, p1]) for p0, p1 in segments]
    if not lines:
        return []
    noded = unary_union(lines)
    faces: list[tuple[list[tuple[float, float]], float, tuple[float, float]]] = []
    for poly in polygonize(noded):
        area = float(poly.area)
        if area < min_area_px:
            continue
        if max_area_px is not None and area > max_area_px:
            continue
        coords = [(float(x), float(y)) for x, y in list(poly.exterior.coords)[:-1]]
        if len(coords) < 3:
            continue
        rep = poly.representative_point()
        faces.append((coords, area, (float(rep.x), float(rep.y))))
    return faces


def polygonize_walls(
    walls: list[WallSegment],
    portals: list[Portal] | None = None,
    *,
    snap_tol: float = 6.0,
    min_area_px: float = 400.0,
    max_area_frac: float = 0.92,
    map_size: tuple[int, int] | None = None,
    backend: TopologyBackend = "auto",
) -> list[RoomPolygon]:
    """Build closed planar room polygons from extracted walls and doorway portals."""
    raw_segments: list[tuple[float, float, float, float]] = [
        (w.x0, w.y0, w.x1, w.y1) for w in walls
    ]
    for p in portals or []:
        raw_segments.append((p.x0, p.y0, p.x1, p.y1))

    if len(raw_segments) < 3:
        return []

    snapped = _snap_segments(raw_segments, snap_tol=snap_tol)
    if len(snapped) < 3:
        return []

    max_area_px: float | None = None
    if map_size is not None and map_size[0] > 0 and map_size[1] > 0:
        max_area_px = float(map_size[0] * map_size[1]) * max_area_frac

    faces: list[tuple[list[tuple[float, float]], float, tuple[float, float]]]
    if backend == "pure":
        faces = _polygonize_pure(snapped, min_area_px, max_area_px)
    elif backend == "shapely":
        faces = _polygonize_shapely(snapped, min_area_px, max_area_px)
    else:
        try:
            faces = _polygonize_shapely(snapped, min_area_px, max_area_px)
        except ImportError:
            faces = _polygonize_pure(snapped, min_area_px, max_area_px)

    # Sort deterministically by (centroid_y, centroid_x, -area)
    faces.sort(key=lambda item: (round(item[2][1], 1), round(item[2][0], 1), -item[1]))

    polygons: list[RoomPolygon] = []
    for idx, (verts, area, center) in enumerate(faces, start=1):
        polygons.append(
            RoomPolygon(
                polygon_id=f"poly_{idx}",
                vertices=[(round(x, 2), round(y, 2)) for x, y in verts],
                area_px=round(area, 2),
                centroid=(round(center[0], 2), round(center[1], 2)),
                bbox=tuple(round(v, 2) for v in _polygon_bbox(verts)),  # type: ignore[arg-type]
            )
        )
    return polygons


def extract_prose_features(room: RoomEntry) -> dict[str, Any]:
    """Extract locks, light sources, and traps described in a room's prose."""
    full_text = "\n".join([*room.read_aloud, *room.body]).strip()
    if not full_text:
        return {"locked": False, "lock_dc": None, "lock_directions": [], "lights": [], "traps": []}

    locked = False
    lock_dc: int | None = None
    lock_directions: list[str] = []
    for m in _LOCK_PATTERN.finditer(full_text):
        snippet = m.group("ctx")
        if _LOCK_DOOR_HINT_RE.search(snippet):
            locked = True
            dc_m = _DC_RE.search(snippet)
            if dc_m and lock_dc is None:
                lock_dc = int(dc_m.group(1))
            for dm in _DIRECTION_RE.finditer(snippet):
                d_norm = dm.group(1).lower()
                if d_norm not in lock_directions:
                    lock_directions.append(d_norm)

    lights: list[dict[str, Any]] = []
    seen_light_kinds: set[str] = set()
    for pat, bright, dim, color, anim in _LIGHT_SPECS:
        m = pat.search(full_text)
        if m:
            matched_word = m.group(0).lower()
            if matched_word in seen_light_kinds:
                continue
            seen_light_kinds.add(matched_word)
            start = max(0, m.start() - 25)
            end = min(len(full_text), m.end() + 35)
            lights.append(
                {
                    "bright": bright,
                    "dim": dim,
                    "color": color,
                    "animation_type": anim,
                    "source_text": full_text[start:end].strip(),
                }
            )

    traps: list[dict[str, Any]] = []
    seen_traps: set[str] = set()
    for m in _TRAP_RE.finditer(full_text):
        t_name = re.sub(r"\s+", " ", m.group("name").strip()).title()
        key = t_name.lower()
        if key in seen_traps:
            continue
        seen_traps.add(key)
        start = max(0, m.start() - 30)
        end = min(len(full_text), m.end() + 90)
        window = full_text[start:end].strip()
        dc_m = _DC_RE.search(window)
        dmg_m = _DAMAGE_RE.search(window)
        traps.append(
            {
                "name": t_name,
                "dc": int(dc_m.group(1)) if dc_m else None,
                "damage": dmg_m.group(1).strip() if dmg_m else "",
                "description": window,
            }
        )

    return {
        "locked": locked,
        "lock_dc": lock_dc,
        "lock_directions": lock_directions,
        "lights": lights,
        "traps": traps,
    }


def _polygon_boundary_dist(px: float, py: float, vertices: list[tuple[float, float]]) -> float:
    n = len(vertices)
    best = float("inf")
    for i in range(n):
        x0, y0 = vertices[i]
        x1, y1 = vertices[(i + 1) % n]
        best = min(best, _point_to_segment_dist(px, py, x0, y0, x1, y1))
    return best


def _portal_matches_direction(
    poly_center: tuple[float, float],
    portal: Portal,
    direction: str,
) -> bool:
    cx, cy = portal.center
    dx = cx - poly_center[0]
    dy = cy - poly_center[1]
    if direction == "north":
        return dy < -4.0 and abs(dy) >= abs(dx) * 0.5
    if direction == "south":
        return dy > 4.0 and abs(dy) >= abs(dx) * 0.5
    if direction == "west":
        return dx < -4.0 and abs(dx) >= abs(dy) * 0.5
    if direction == "east":
        return dx > 4.0 and abs(dx) >= abs(dy) * 0.5
    return False


def _offset_interior_point(
    poly: RoomPolygon,
    idx: int,
    total: int,
    step_px: float,
) -> tuple[float, float]:
    """Spread multiple features inside a polygon without leaving its interior."""
    cx, cy = poly.centroid
    if total <= 1:
        return (round(cx, 2), round(cy, 2))
    angle = (2.0 * math.pi * idx) / total
    cand_x = cx + math.cos(angle) * step_px
    cand_y = cy + math.sin(angle) * step_px
    if _point_in_polygon(cand_x, cand_y, poly.vertices):
        return (round(cand_x, 2), round(cand_y, 2))
    return (round(cx, 2), round(cy, 2))


def link_room_topology(
    polygons: list[RoomPolygon],
    rooms: list[RoomEntry],
    pins: list[MapPin],
    portals: list[Portal],
    *,
    pixels_per_grid: int = 64,
    snap_pin_dist: float | None = None,
) -> list[RoomPolygon]:
    """Spatially bind map pins, portals, room adjacency, and prose locks/lights/traps to polygons."""
    if not polygons:
        return []

    ppg = max(16.0, float(pixels_per_grid))
    pin_tol = float(snap_pin_dist) if snap_pin_dist is not None else ppg * 0.5
    room_by_id: dict[str, RoomEntry] = {r.room_id.upper(): r for r in rooms}
    pin_by_id: dict[str, MapPin] = {p.pin_id: p for p in pins}
    portal_by_id: dict[str, Portal] = {p.portal_id: p for p in portals}

    # 1. Assign pins spatially to enclosing polygons (prefer smallest containing polygon)
    for pin in pins:
        enclosing = [poly for poly in polygons if _point_in_polygon(pin.x, pin.y, poly.vertices)]
        target: RoomPolygon | None = None
        if enclosing:
            target = min(enclosing, key=lambda p: p.area_px)
        else:
            nearest = min(
                polygons,
                key=lambda p: _polygon_boundary_dist(pin.x, pin.y, p.vertices),
            )
            if _polygon_boundary_dist(pin.x, pin.y, nearest.vertices) <= pin_tol:
                target = nearest

        if target is None:
            continue
        if pin.pin_id not in target.pin_ids:
            target.pin_ids.append(pin.pin_id)
        if pin.kind == "room" and not target.room_id:
            target.room_id = pin.room_id
        elif pin.kind == "secret" and not target.room_id and pin.room_id.upper() in room_by_id:
            target.room_id = pin.room_id

    # 2. Link portals to bordering polygons and derive room-to-room adjacency
    portal_tol = max(10.0, ppg * 0.25)
    for portal in portals:
        px, py = portal.center
        pdx, pdy = portal.x1 - portal.x0, portal.y1 - portal.y0
        plen = math.hypot(pdx, pdy)
        probe_pts: list[tuple[float, float]] = []
        if plen > 1e-3:
            nx, ny = -pdy / plen, pdx / plen
            eps = max(6.0, min(14.0, ppg * 0.2))
            probe_pts.append((px + nx * eps, py + ny * eps))
            probe_pts.append((px - nx * eps, py - ny * eps))

        touching: list[RoomPolygon] = []
        for poly in polygons:
            hit_probe = any(_point_in_polygon(qx, qy, poly.vertices) for qx, qy in probe_pts)
            hit_edge = _polygon_boundary_dist(px, py, poly.vertices) <= portal_tol
            if hit_probe or hit_edge:
                touching.append(poly)
                if portal.portal_id not in poly.portal_ids:
                    poly.portal_ids.append(portal.portal_id)

        if len(touching) >= 2:
            for i in range(len(touching)):
                for j in range(i + 1, len(touching)):
                    a, b = touching[i], touching[j]
                    label_a = a.room_id or a.polygon_id
                    label_b = b.room_id or b.polygon_id
                    if label_b not in a.adjacent_room_ids:
                        a.adjacent_room_ids.append(label_b)
                    if label_a not in b.adjacent_room_ids:
                        b.adjacent_room_ids.append(label_a)

    # 3. Link prose locks, lights, and traps to each room's enclosing polygon
    light_seq = 0
    trap_seq = 0
    for poly in polygons:
        if not poly.room_id:
            continue
        room = room_by_id.get(poly.room_id.upper())
        if room is None:
            continue
        feats = extract_prose_features(room)

        if feats["locked"]:
            poly.locked = True
            poly.lock_dc = feats["lock_dc"]
            cand_portals = [
                portal_by_id[pid]
                for pid in poly.portal_ids
                if pid in portal_by_id and not portal_by_id[pid].secret
            ]
            dirs: list[str] = feats["lock_directions"]
            matched_portals = (
                [p for p in cand_portals if any(_portal_matches_direction(poly.centroid, p, d) for d in dirs)]
                if dirs
                else []
            )
            to_lock = matched_portals or (cand_portals if len(cand_portals) == 1 else [])
            for p in to_lock:
                p.locked = True
                p.closed = True

        light_specs = feats["lights"]
        for l_idx, l_spec in enumerate(light_specs):
            light_seq += 1
            lx, ly = _offset_interior_point(poly, l_idx, len(light_specs), step_px=ppg * 0.35)
            poly.lights.append(
                RoomLight(
                    light_id=f"light_{light_seq}",
                    room_id=poly.room_id,
                    x=lx,
                    y=ly,
                    bright=float(l_spec["bright"]),
                    dim=float(l_spec["dim"]),
                    color=str(l_spec["color"]),
                    animation_type=str(l_spec["animation_type"]),
                    source_text=str(l_spec["source_text"]),
                )
            )

        trap_pins = [
            pin_by_id[pid]
            for pid in poly.pin_ids
            if pid in pin_by_id and pin_by_id[pid].kind == "trap"
        ]
        trap_specs = feats["traps"]
        for t_idx, t_spec in enumerate(trap_specs):
            trap_seq += 1
            if t_idx < len(trap_pins):
                tx, ty = trap_pins[t_idx].x, trap_pins[t_idx].y
            else:
                tx, ty = _offset_interior_point(poly, t_idx, len(trap_specs), step_px=ppg * 0.30)
            poly.traps.append(
                RoomTrap(
                    trap_id=f"trap_{trap_seq}",
                    room_id=poly.room_id,
                    x=round(tx, 2),
                    y=round(ty, 2),
                    name=str(t_spec["name"]),
                    dc=t_spec["dc"],
                    damage=str(t_spec["damage"]),
                    description=str(t_spec["description"]),
                )
            )

    return polygons


def build_room_topology(
    walls: list[WallSegment],
    portals: list[Portal],
    rooms: list[RoomEntry],
    pins: list[MapPin],
    *,
    pixels_per_grid: int = 64,
    map_size: tuple[int, int] | None = None,
    snap_tol: float = 6.0,
    min_area_px: float = 400.0,
    backend: TopologyBackend = "auto",
) -> list[RoomPolygon]:
    """Polygonize walls+portals and spatially link pins, adjacency, locks, lights, and traps."""
    polygons = polygonize_walls(
        walls,
        portals,
        snap_tol=snap_tol,
        min_area_px=min_area_px,
        map_size=map_size,
        backend=backend,
    )
    return link_room_topology(
        polygons,
        rooms,
        pins,
        portals,
        pixels_per_grid=pixels_per_grid,
    )
