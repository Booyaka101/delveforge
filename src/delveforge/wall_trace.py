"""Grid detection, grid-line suppression, wall vectorization, and portal detection."""

from __future__ import annotations

import base64
import math
from typing import Any

import cv2
import numpy as np

from .models import GridInfo, MapPin, Portal, RoomPolygon, VectorGeometry, WallSegment


def _fundamental_period(profile: np.ndarray, min_p: int = 16, max_p: int = 200) -> tuple[int, float, float, float]:
    """Estimate dominant fundamental grid spacing (pixels), offset, confidence, and raw prominence."""
    n = profile.size
    if n < min_p * 3:
        return 64, 0.0, 0.0, 0.0

    # High-pass filter removes wide walls so repeating thin grid lines stand out
    smooth = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (9, 1), 0).ravel()
    hp = np.maximum(0.0, profile.astype(np.float32) - smooth)
    energy = float(np.dot(hp, hp))
    if energy <= 1e-6:
        return 64, 0.0, 0.0, 0.0

    # Normalized autocorrelation + comb filter scoring
    centered = hp - hp.mean()
    c_energy = float(np.dot(centered, centered))
    if c_energy <= 1e-6:
        return 64, 0.0, 0.0, 0.0
    ac = np.correlate(centered, centered, mode="full")[n - 1 :] / c_energy

    hi = min(max_p, n // 3)
    if hi <= min_p:
        return 64, 0.0, 0.0, 0.0

    best_p = 64
    best_comb = -1.0
    comb_scores: dict[int, float] = {}
    prom_scores: dict[int, float] = {}
    best_offset_for: dict[int, float] = {}
    mean_hp = float(hp.mean()) + 1e-5

    for p in range(min_p, hi + 1):
        limit = (n // p) * p
        if limit < p * 2:
            continue
        folded = hp[:limit].reshape(-1, p).mean(axis=0)
        off = int(np.argmax(folded))
        peak = float(folded[off])
        baseline = float(np.median(folded))
        prom = max(0.0, peak - baseline)
        # Comb prominence combined with autocorrelation peak at lag p
        comb = prom * (0.5 + 0.5 * max(0.0, float(ac[p])))
        comb_scores[p] = comb
        prom_scores[p] = prom / mean_hp
        best_offset_for[p] = float(off)
        if comb > best_comb:
            best_comb = comb
            best_p = p

    if best_comb <= 0:
        return 64, 0.0, 0.0, 0.0

    # Harmonic guard: if P/2 or P/3 has strong comb prominence (>=55%) and real autocorrelation, prefer fundamental
    for div in (2, 3):
        cand = round(best_p / div)
        if cand >= min_p:
            cands = list(range(max(min_p, cand - 1), cand + 2))
            valid = [c for c in cands if comb_scores.get(c, 0.0) >= 0.55 * best_comb and ac[c] >= 0.20]
            if valid:
                sub_p = max(valid, key=lambda c: comb_scores[c])
                best_p = sub_p
                best_comb = comb_scores[sub_p]
                break

    raw_ratio = float(prom_scores.get(best_p, 0.0))
    conf = float(np.clip(best_comb / (float(hp.std()) + 1e-5), 0.0, 1.0))
    return int(best_p), best_offset_for.get(best_p, 0.0), round(conf, 4), round(raw_ratio, 3)


def _is_inverted_blueprint(gray: np.ndarray, wall_threshold: int = 95) -> bool:
    """Return True when the map draws thin bright structural walls on a dark floor."""
    if float((gray < int(wall_threshold)).mean()) <= 0.58:
        return False
    bright_thresh = max(145, 255 - int(wall_threshold))
    bright_raw = (gray > bright_thresh).astype(np.uint8) * 255
    bright_area = int((bright_raw > 0).sum())
    bright_frac = bright_area / max(1, gray.size)
    if not (0.005 <= bright_frac <= 0.25):
        return False
    # Wide white corridors survive a 17x17 opening; thin bright walls erode almost completely
    bright_core = cv2.morphologyEx(bright_raw, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    return (int((bright_core > 0).sum()) / max(1, bright_area)) < 0.25


def _thin_line_response(gray: np.ndarray) -> np.ndarray:
    """Isolate thin 1-2px grid lines while masking out thick structural walls (>=3px)."""
    med = cv2.medianBlur(gray, 5).astype(np.float32)
    gf = gray.astype(np.float32)
    if _is_inverted_blueprint(gray):
        wall_seed = (gray > 160).astype(np.uint8)
    else:
        wall_seed = (gray < 105).astype(np.uint8)
    wall_core = cv2.morphologyEx(wall_seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    thick_wall = cv2.dilate(wall_core, np.ones((7, 7), np.uint8)) > 0
    res = np.abs(gf - med)
    res[thick_wall] = 0.0
    return np.clip((res - 8.0) / 28.0, 0.0, 1.0)


def detect_grid(
    image_rgb: np.ndarray,
    override_pixels_per_grid: int | None = None,
) -> GridInfo:
    """Detect square or faint hex grid spacing via thin-line projection autocorrelation."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if override_pixels_per_grid is not None and override_pixels_per_grid >= 8:
        return GridInfo(
            grid_type="square",
            pixels_per_grid=int(override_pixels_per_grid),
            offset_x=0.0,
            offset_y=0.0,
            confidence=1.0,
        )

    thin = _thin_line_response(gray)
    px = thin.mean(axis=0)
    py = thin.mean(axis=1)

    period_x, off_x, conf_x, raw_x = _fundamental_period(px)
    period_y, off_y, conf_y, raw_y = _fundamental_period(py)
    raw_sq = max(raw_x, raw_y)

    # Check 30/-30/60-degree projections to detect faint hex grids (diagonal lines project weakly at 0 deg)
    h, w = gray.shape
    center = (w * 0.5, h * 0.5)
    y0, y1 = int(h * 0.18), int(h * 0.82)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    best_hex_raw = 0.0
    best_hex_conf = 0.0
    best_hex_p = 64
    if min(h, w) >= 160:
        for ang in (30.0, -30.0, 60.0):
            rot_mat = cv2.getRotationMatrix2D(center, ang, 1.0)
            rotated = cv2.warpAffine(thin, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            crop = rotated[y0:y1, x0:x1]
            for axis in (1, 0):
                proj = crop.mean(axis=1 - axis)
                p_h, _, c_h, r_h = _fundamental_period(proj)
                if r_h > best_hex_raw:
                    best_hex_raw = r_h
                    best_hex_conf = c_h
                    best_hex_p = p_h

    if best_hex_raw > raw_sq * 1.25 and best_hex_raw >= 6.0:
        return GridInfo(
            grid_type="hex",
            pixels_per_grid=max(16, best_hex_p),
            offset_x=0.0,
            offset_y=0.0,
            confidence=best_hex_conf,
        )

    if abs(period_x - period_y) <= 3:
        ppg = int(round((period_x * conf_x + period_y * conf_y) / max(1e-5, conf_x + conf_y)))
        conf = round(0.5 * (conf_x + conf_y), 4)
    elif raw_x >= raw_y:
        ppg, conf = period_x, conf_x
    else:
        ppg, conf = period_y, conf_y

    if conf < 0.12 or raw_sq < 2.0:
        return GridInfo(grid_type="none", pixels_per_grid=64, offset_x=0.0, offset_y=0.0, confidence=conf)

    return GridInfo(
        grid_type="square",
        pixels_per_grid=max(16, ppg),
        offset_x=round(off_x, 2),
        offset_y=round(off_y, 2),
        confidence=conf,
    )


def suppress_grid_lines(
    gray: np.ndarray,
    grid_info: GridInfo,
    wall_threshold: int = 95,
    wall_min_thickness: int = 3,
    invert_walls: bool = False,
) -> np.ndarray:
    """Suppress thin periodic grid lines on floor regions while preserving thick aligned walls."""
    if grid_info.grid_type != "square" or grid_info.confidence < 0.15:
        return gray.copy()

    out = gray.copy()
    h, w = out.shape
    p = max(16, int(grid_info.pixels_per_grid))
    ox = int(round(grid_info.offset_x)) % p
    oy = int(round(grid_info.offset_y)) % p

    # Identify pixels belonging to thin (1-2px) grid lines vs thick walls (>= wall_min_thickness)
    k = max(2, int(wall_min_thickness))
    if invert_walls:
        bright_thresh = max(145, 255 - int(wall_threshold))
        thick_seed = (gray > bright_thresh).astype(np.uint8) * 255
    else:
        thick_seed = (gray < wall_threshold).astype(np.uint8) * 255
    thick_core = cv2.morphologyEx(thick_seed, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    thick_dilated = cv2.dilate(thick_core, np.ones((3, 3), np.uint8), iterations=1)

    med_h = cv2.medianBlur(gray, 5)
    grid_mask = np.zeros((h, w), dtype=bool)
    half_band = 1

    for gx in range(ox, w, p):
        x0, x1 = max(0, gx - half_band), min(w, gx + half_band + 1)
        grid_mask[:, x0:x1] = True
    for gy in range(oy, h, p):
        y0, y1 = max(0, gy - half_band), min(h, gy + half_band + 1)
        grid_mask[y0:y1, :] = True

    replace_mask = grid_mask & (thick_dilated == 0)
    out[replace_mask] = med_h[replace_mask]
    return out


def _morphological_thinning(binary: np.ndarray) -> np.ndarray:
    """Thin a binary 0/255 mask to a 1px skeleton."""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(binary)

    img = (binary > 0).astype(np.uint8) * 255
    skel = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _effective_wall_luma(image_rgb: np.ndarray, gray: np.ndarray, wall_threshold: int) -> np.ndarray:
    """Lower luminance on strong chromatic ink strokes (e.g. TSR blue) on bright parchment."""
    if float(np.median(gray)) <= 160.0:
        return gray
    rgb_i16 = image_rgb.astype(np.int16)
    min_rgb = rgb_i16.min(axis=2)
    chroma = rgb_i16.max(axis=2) - min_rgb
    ink_cap = max(65, int(wall_threshold) - 20)
    boost = (chroma >= 35) & (min_rgb <= ink_cap)
    if not np.any(boost):
        return gray
    out = gray.copy()
    out[boost] = np.minimum(gray[boost].astype(np.int16), min_rgb[boost] + 45).astype(np.uint8)
    return out


def extract_wall_mask(
    image_rgb: np.ndarray,
    grid_info: GridInfo,
    *,
    wall_threshold: int = 95,
    wall_min_thickness: int = 3,
    hatch_suppression: bool = True,
    erase_rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Produce a clean binary mask of structural dungeon walls free of grid lines and hatch noise."""
    raw_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    t = max(1, int(wall_min_thickness))
    bright_thresh = max(145, 255 - int(wall_threshold))
    use_inverted_blueprint = _is_inverted_blueprint(raw_gray, wall_threshold)

    if use_inverted_blueprint:
        clean_raw = suppress_grid_lines(
            raw_gray,
            grid_info,
            wall_threshold=wall_threshold,
            wall_min_thickness=wall_min_thickness,
            invert_walls=True,
        )
        wall_mask = (clean_raw > bright_thresh).astype(np.uint8) * 255
    else:
        gray = _effective_wall_luma(image_rgb, raw_gray, wall_threshold)
        clean_gray = suppress_grid_lines(
            gray,
            grid_info,
            wall_threshold=wall_threshold,
            wall_min_thickness=wall_min_thickness,
            invert_walls=False,
        )
        wall_mask = (clean_gray < int(wall_threshold)).astype(np.uint8) * 255

    # Remove 1-2px thin floor/hatch strokes via morphological opening
    if t >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (t, t))
        wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_OPEN, kernel)

    # Suppress wispy cross-hatching fringe adjacent to walls
    if hatch_suppression and t >= 2:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(wall_mask)
        filtered = np.zeros_like(wall_mask)
        min_area = max(18, t * t * 3)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area >= min_area and max(bw, bh) >= max(8, t * 3):
                filtered[labels == i] = 255
        wall_mask = filtered

    # Apply interactive user eraser rects
    h, w = wall_mask.shape
    for rx0, ry0, rx1, ry1 in erase_rects or []:
        cx0, cy0 = max(0, int(rx0)), max(0, int(ry0))
        cx1, cy1 = min(w, int(rx1)), min(h, int(ry1))
        if cx1 > cx0 and cy1 > cy0:
            wall_mask[cy0:cy1, cx0:cx1] = 0

    return wall_mask


def _trace_skeleton_polylines(skel: np.ndarray, simplify_eps: float = 2.0) -> list[list[tuple[int, int]]]:
    """Convert a 1px skeleton mask into simplified polylines splitting at junctions."""
    pts = (skel > 0).astype(np.uint8)
    h, w = pts.shape
    if not np.any(pts):
        return []

    # Compute 8-connected degree for every skeleton pixel
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(pts, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT) * pts

    ys, xs = np.where(pts > 0)
    pixel_set = set(zip(xs.tolist(), ys.tolist(), strict=True))
    junctions = {(x, y) for x, y in pixel_set if deg[y, x] >= 3}
    endpoints = {(x, y) for x, y in pixel_set if deg[y, x] == 1}

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[list[tuple[int, int]]] = []

    def _neighbors(pt: tuple[int, int]) -> list[tuple[int, int]]:
        px, py = pt
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = px + dx, py + dy
                if 0 <= nx < w and 0 <= ny < h and pts[ny, nx] > 0:
                    out.append((nx, ny))
        return out

    def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def _walk_chain(start: tuple[int, int], nb: tuple[int, int], stop_on_junction: bool) -> list[tuple[int, int]]:
        chain = [start, nb]
        visited_edges.add(_edge_key(start, nb))
        curr, prev = nb, start
        while not (stop_on_junction and curr in junctions):
            next_cands = [p for p in _neighbors(curr) if p != prev and _edge_key(curr, p) not in visited_edges]
            if not next_cands:
                break
            nxt = next_cands[0]
            visited_edges.add(_edge_key(curr, nxt))
            chain.append(nxt)
            prev, curr = curr, nxt
            if (stop_on_junction and curr in endpoints) or (not stop_on_junction and curr == start):
                break
        return chain

    # Walk open branches starting from endpoints/junctions first, then closed loops
    for start in sorted(endpoints) + sorted(junctions):
        for nb in _neighbors(start):
            if _edge_key(start, nb) not in visited_edges:
                polylines.append(_walk_chain(start, nb, stop_on_junction=True))

    for pt in sorted(pixel_set):
        for nb in _neighbors(pt):
            if _edge_key(pt, nb) not in visited_edges:
                polylines.append(_walk_chain(pt, nb, stop_on_junction=False))

    simplified: list[list[tuple[int, int]]] = []
    for chain in polylines:
        if len(chain) < 2:
            continue
        arr = np.array(chain, dtype=np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(arr, epsilon=simplify_eps, closed=False)
        pts_out = [(int(round(p[0][0])), int(round(p[0][1]))) for p in approx]
        if len(pts_out) >= 2:
            simplified.append(pts_out)
    return simplified


def vectorize_wall_mask(
    wall_mask: np.ndarray,
    *,
    min_segment_len: float = 10.0,
    simplify_eps: float = 2.5,
) -> list[WallSegment]:
    """Vectorize structural wall mask into clean WallSegment edges."""
    if not np.any(wall_mask > 0):
        return []

    dist = cv2.distanceTransform(wall_mask, cv2.DIST_L2, 5)
    # Separate thin/medium structural walls (<= 22px wide) from solid exterior rock fills
    has_solid_rock = float(dist.max()) > 12.0
    segments: list[WallSegment] = []
    seg_idx = 0

    def _add_polyline(pts: list[tuple[int, int]]) -> None:
        nonlocal seg_idx
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            length = math.hypot(x1 - x0, y1 - y0)
            if length < min_segment_len:
                continue
            seg_idx += 1
            segments.append(
                WallSegment(
                    wall_id=f"w_{seg_idx}",
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                )
            )

    if has_solid_rock:
        # Solid-rock dungeon style: extract room boundary contours along rock/floor transitions
        rock_mask = ((dist > 1.0)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(rock_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 80:
                continue
            approx = cv2.approxPolyDP(cnt, epsilon=simplify_eps, closed=True)
            pts = [(int(p[0][0]), int(p[0][1])) for p in approx]
            if len(pts) >= 3:
                pts.append(pts[0])
                _add_polyline(pts)

        # Also skeletonize any thinner interior partition walls that didn't form deep rock fills
        thin_only = ((wall_mask > 0) & (dist <= 9.0)).astype(np.uint8) * 255
        if np.any(thin_only):
            # Exclude pixels sitting on the outer boundary of solid rock already traced above
            rock_edge = cv2.dilate(((dist > 9.0)).astype(np.uint8) * 255, np.ones((19, 19), np.uint8))
            interior_walls = ((thin_only > 0) & (rock_edge == 0)).astype(np.uint8) * 255
            if np.any(interior_walls):
                skel = _morphological_thinning(interior_walls)
                for poly in _trace_skeleton_polylines(skel, simplify_eps=simplify_eps):
                    _add_polyline(poly)
    else:
        # Clean line/wall stroke style: thin to centerlines and vectorize chains
        closed_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        skel = _morphological_thinning(closed_mask)
        for poly in _trace_skeleton_polylines(skel, simplify_eps=simplify_eps):
            _add_polyline(poly)

    return _merge_collinear_segments(segments)


def _snap_wall_endpoints(
    segments: list[WallSegment],
    snap_tol: float = 2.5,
) -> list[WallSegment]:
    """Snap near-coincident endpoints and remove duplicate/reversed vector wall segments."""
    if not segments:
        return []

    centers: list[tuple[float, float]] = []
    counts: list[int] = []

    def _cluster(x: float, y: float) -> int:
        best_idx = -1
        best_d = snap_tol
        for idx, (cx, cy) in enumerate(centers):
            d = math.hypot(x - cx, y - cy)
            if d <= best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            n = counts[best_idx]
            cx, cy = centers[best_idx]
            centers[best_idx] = ((cx * n + x) / (n + 1), (cy * n + y) / (n + 1))
            counts[best_idx] = n + 1
            return best_idx
        centers.append((x, y))
        counts.append(1)
        return len(centers) - 1

    edges: list[tuple[int, int, int, int]] = []
    for seg in segments:
        u = _cluster(seg.x0, seg.y0)
        v = _cluster(seg.x1, seg.y1)
        if u != v:
            edges.append((u, v, seg.door, seg.ds))

    seen: set[tuple[int, int]] = set()
    out: list[WallSegment] = []
    for u, v, door, ds in edges:
        key = (u, v) if u < v else (v, u)
        if key in seen:
            continue
        seen.add(key)
        p0, p1 = centers[u], centers[v]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1.0:
            continue
        out.append(
            WallSegment(
                wall_id=f"w_{len(out) + 1}",
                x0=round(p0[0], 2),
                y0=round(p0[1], 2),
                x1=round(p1[0], 2),
                y1=round(p1[1], 2),
                door=door,
                ds=ds,
            )
        )
    return out


def _estimate_axis_vector_spacing(coords: list[float], min_p: float = 14.0, max_p: float = 220.0) -> tuple[int, float, float] | None:
    """Estimate dominant periodic spacing (pixels), offset, and consistency from sorted line positions."""
    if len(coords) < 3:
        return None
    # Deduplicate positions within 2px
    dedup: list[float] = []
    for c in sorted(coords):
        if not dedup or c - dedup[-1] > 2.0:
            dedup.append(c)
    if len(dedup) < 3:
        return None
    diffs = [round(dedup[i + 1] - dedup[i]) for i in range(len(dedup) - 1)]
    valid = [d for d in diffs if min_p <= d <= max_p]
    if len(valid) < 2:
        return None
    median_p = float(np.median(valid))
    inliers = [d for d in valid if abs(d - median_p) <= 2.5]
    consistency = len(inliers) / max(1, len(valid))
    if len(inliers) < 2 or consistency < 0.55:
        return None
    ppg = max(16, int(round(float(np.mean(inliers)))))
    offsets = [c % ppg for c in dedup]
    off = round(float(np.median(offsets)), 2)
    return ppg, off, round(min(1.0, consistency), 4)


def detect_vector_grid(grid_lines_x: list[float], grid_lines_y: list[float]) -> GridInfo | None:
    """Detect square grid geometry directly from thin PDF vector grid lines when periodic."""
    rx = _estimate_axis_vector_spacing(grid_lines_x)
    ry = _estimate_axis_vector_spacing(grid_lines_y)
    if rx is None or ry is None:
        return None
    px, ox, cx = rx
    py, oy, cy = ry
    if abs(px - py) > 3:
        return None
    ppg = int(round(0.5 * (px + py)))
    return GridInfo(
        grid_type="square",
        pixels_per_grid=max(16, ppg),
        offset_x=ox,
        offset_y=oy,
        confidence=round(0.5 * (cx + cy), 4),
    )


def _merge_collinear_segments(segments: list[WallSegment], angle_tol_deg: float = 6.0, gap_tol: float = 5.0) -> list[WallSegment]:
    """Merge nearly collinear touching wall fragments into clean straight segments."""
    if len(segments) <= 1:
        return segments

    merged: list[WallSegment] = []
    used = [False] * len(segments)
    cos_tol = math.cos(math.radians(angle_tol_deg))

    for i, s in enumerate(segments):
        if used[i]:
            continue
        used[i] = True
        x0, y0, x1, y1 = s.x0, s.y0, s.x1, s.y1
        changed = True
        while changed:
            changed = False
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if ln < 1e-6:
                break
            ux, uy = dx / ln, dy / ln
            for j, cand in enumerate(segments):
                if used[j]:
                    continue
                cdx, cdy = cand.x1 - cand.x0, cand.y1 - cand.y0
                cln = math.hypot(cdx, cdy)
                if cln < 1e-6:
                    continue
                dot = abs((cdx / cln) * ux + (cdy / cln) * uy)
                if dot < cos_tol:
                    continue
                # Perpendicular distance from cand endpoints to current line
                d_perp0 = abs((cand.x0 - x0) * (-uy) + (cand.y0 - y0) * ux)
                d_perp1 = abs((cand.x1 - x0) * (-uy) + (cand.y1 - y0) * ux)
                if max(d_perp0, d_perp1) > 4.0:
                    continue
                # Check 1D projection overlap / small touch gap
                t_c0 = (cand.x0 - x0) * ux + (cand.y0 - y0) * uy
                t_c1 = (cand.x1 - x0) * ux + (cand.y1 - y0) * uy
                lo, hi = min(t_c0, t_c1), max(t_c0, t_c1)
                if hi < -gap_tol or lo > ln + gap_tol:
                    continue
                new_lo = min(0.0, lo)
                new_hi = max(ln, hi)
                nx0 = x0 + new_lo * ux
                ny0 = y0 + new_lo * uy
                nx1 = x0 + new_hi * ux
                ny1 = y0 + new_hi * uy
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1
                used[j] = True
                changed = True
        merged.append(
            WallSegment(
                wall_id=f"w_{len(merged) + 1}",
                x0=round(x0, 2),
                y0=round(y0, 2),
                x1=round(x1, 2),
                y1=round(y1, 2),
                door=s.door,
                ds=s.ds,
            )
        )
    return merged


def _gap_has_door_signal(
    gray: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    wall_threshold: int,
    dark_mode: bool = False,
) -> bool:
    """Check if the gap between two collinear wall endpoints contains a door leaf, swing arc, or jamb."""
    h, w = gray.shape
    cx = 0.5 * (p0[0] + p1[0])
    cy = 0.5 * (p0[1] + p1[1])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 10.0:
        return False

    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # Sample an oriented band across the gap (width=length*0.75, depth=24px perpendicular)
    samples: list[int] = []
    for s_off in np.linspace(-0.35 * length, 0.35 * length, 9):
        for n_off in range(-10, 11, 2):
            sx = int(round(cx + s_off * ux + n_off * nx))
            sy = int(round(cy + s_off * uy + n_off * ny))
            if 0 <= sx < w and 0 <= sy < h:
                samples.append(int(gray[sy, sx]))
    if not samples:
        return False

    arr = np.array(samples, dtype=np.float32)
    if dark_mode:
        floor_est = float(np.percentile(arr, 15))
        door_ink_frac = float((arr > max(255.0 - wall_threshold - 65.0, floor_est + 28.0)).mean())
    else:
        floor_est = float(np.percentile(arr, 85))
        door_ink_frac = float((arr < min(float(wall_threshold) + 65.0, floor_est - 22.0)).mean())
    return door_ink_frac >= 0.04


def _gap_has_vector_door_hint(
    p0: tuple[float, float],
    p1: tuple[float, float],
    door_hints: list[tuple[float, float, float, float]] | None,
) -> bool:
    """Return True if any extracted PDF vector door leaf or swing arc bridges the wall gap."""
    if not door_hints:
        return False
    cx, cy = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    gap = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    tol = max(14.0, gap * 0.65)
    for hx0, hy0, hx1, hy1 in door_hints:
        hcx, hcy = 0.5 * (hx0 + hx1), 0.5 * (hy0 + hy1)
        if math.hypot(hcx - cx, hcy - cy) <= tol:
            return True
    return False


def detect_portals(
    image_rgb: np.ndarray,
    walls: list[WallSegment],
    grid_info: GridInfo,
    pins: list[MapPin] | None = None,
    *,
    wall_threshold: int = 95,
    vector_door_hints: list[tuple[float, float, float, float]] | None = None,
) -> list[Portal]:
    """Detect door portals in collinear wall gaps and near secret ('S') map markers."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    dark_mode = _is_inverted_blueprint(gray, wall_threshold)
    ppg = max(16.0, float(grid_info.pixels_per_grid))
    min_gap = max(16.0, 0.30 * ppg)
    max_gap = max(min_gap + 12.0, 1.85 * ppg)

    # Pre-index endpoints for each wall
    portals: list[Portal] = []
    used_centers: list[tuple[float, float]] = []
    secret_pins = [p for p in (pins or []) if p.kind == "secret"]

    cos_tol = math.cos(math.radians(10.0))

    for i in range(len(walls)):
        wi = walls[i]
        dxi, dyi = wi.x1 - wi.x0, wi.y1 - wi.y0
        li = math.hypot(dxi, dyi)
        if li < 12.0:
            continue
        uxi, uyi = dxi / li, dyi / li

        for j in range(i + 1, len(walls)):
            wj = walls[j]
            dxj, dyj = wj.x1 - wj.x0, wj.y1 - wj.y0
            lj = math.hypot(dxj, dyj)
            if lj < 12.0:
                continue
            uxj, uyj = dxj / lj, dyj / lj
            if abs(uxi * uxj + uyi * uyj) < cos_tol:
                continue

            # Find closest endpoint pair between wi and wj
            ep_pairs = [
                ((wi.x0, wi.y0), (wj.x0, wj.y0)),
                ((wi.x0, wi.y0), (wj.x1, wj.y1)),
                ((wi.x1, wi.y1), (wj.x0, wj.y0)),
                ((wi.x1, wi.y1), (wj.x1, wj.y1)),
            ]
            best_pair = min(ep_pairs, key=lambda pair: math.hypot(pair[0][0] - pair[1][0], pair[0][1] - pair[1][1]))
            p0, p1 = best_pair
            gap = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if not (min_gap <= gap <= max_gap):
                continue

            # Ensure the gap runs along the shared wall axis (not two parallel walls across a hallway!)
            gux, guy = (p1[0] - p0[0]) / gap, (p1[1] - p0[1]) / gap
            if abs(gux * uxi + guy * uyi) < 0.88:
                continue
            # Ensure lateral alignment between the two wall lines
            d_perp = abs((p1[0] - wi.x0) * (-uyi) + (p1[1] - wi.y0) * uxi)
            if d_perp > 10.0:
                continue

            cx, cy = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            if any(math.hypot(cx - ucx, cy - ucy) < min_gap for ucx, ucy in used_centers):
                continue

            near_secret = any(math.hypot(sp.x - cx, sp.y - cy) <= ppg * 0.9 for sp in secret_pins)
            has_vec_door = _gap_has_vector_door_hint(p0, p1, vector_door_hints)
            if near_secret or has_vec_door or _gap_has_door_signal(gray, p0, p1, wall_threshold, dark_mode=dark_mode):
                used_centers.append((cx, cy))
                portals.append(
                    Portal(
                        portal_id=f"p_{len(portals) + 1}",
                        x0=round(p0[0], 2),
                        y0=round(p0[1], 2),
                        x1=round(p1[0], 2),
                        y1=round(p1[1], 2),
                        closed=True,
                        freestanding=False,
                        secret=near_secret,
                    )
                )

    # Also emit secret door portals where an 'S' pin sits directly on a continuous wall segment
    for sp in secret_pins:
        if any(math.hypot(sp.x - p.center[0], sp.y - p.center[1]) <= ppg * 0.9 for p in portals):
            continue
        best_proj: tuple[float, float, float, float] | None = None
        best_dist = ppg * 0.65
        half_door = ppg * 0.35
        for wseg in walls:
            wx, wy = wseg.x1 - wseg.x0, wseg.y1 - wseg.y0
            l2 = wx * wx + wy * wy
            if l2 < 1e-6:
                continue
            t = max(0.0, min(1.0, ((sp.x - wseg.x0) * wx + (sp.y - wseg.y0) * wy) / l2))
            px = wseg.x0 + t * wx
            py = wseg.y0 + t * wy
            d = math.hypot(sp.x - px, sp.y - py)
            if d < best_dist:
                best_dist = d
                ln = math.sqrt(l2)
                ux, uy = wx / ln, wy / ln
                best_proj = (px - ux * half_door, py - uy * half_door, px + ux * half_door, py + uy * half_door)
        if best_proj is not None:
            portals.append(
                Portal(
                    portal_id=f"p_{len(portals) + 1}",
                    x0=round(best_proj[0], 2),
                    y0=round(best_proj[1], 2),
                    x1=round(best_proj[2], 2),
                    y1=round(best_proj[3], 2),
                    closed=True,
                    freestanding=False,
                    secret=True,
                )
            )

    return portals


def split_walls_for_portals(
    walls: list[WallSegment],
    portals: list[Portal],
    *,
    min_piece_len: float = 6.0,
) -> list[WallSegment]:
    """Cut solid walls around overlapping portals so opening a secret door actually clears LOS and movement."""
    if not walls or not portals:
        return walls

    out: list[WallSegment] = []
    next_id = 0
    for w in walls:
        if w.door != 0:
            next_id += 1
            out.append(WallSegment(wall_id=f"w_{next_id}", x0=w.x0, y0=w.y0, x1=w.x1, y1=w.y1, door=w.door, ds=w.ds))
            continue
        dx, dy = w.x1 - w.x0, w.y1 - w.y0
        lw = math.hypot(dx, dy)
        if lw < min_piece_len:
            continue
        ux, uy = dx / lw, dy / lw

        cuts: list[tuple[float, float]] = []
        for p in portals:
            pdx, pdy = p.x1 - p.x0, p.y1 - p.y0
            lp = math.hypot(pdx, pdy)
            if lp < 8.0:
                continue
            if abs((pdx / lp) * ux + (pdy / lp) * uy) < 0.96:
                continue
            cx, cy = p.center
            d_perp = abs((cx - w.x0) * (-uy) + (cy - w.y0) * ux)
            if d_perp > 8.0:
                continue
            t0 = (p.x0 - w.x0) * ux + (p.y0 - w.y0) * uy
            t1 = (p.x1 - w.x0) * ux + (p.y1 - w.y0) * uy
            lo, hi = max(0.0, min(t0, t1)), min(lw, max(t0, t1))
            if hi - lo >= 0.65 * lp:
                cuts.append((lo, hi))

        if not cuts:
            next_id += 1
            out.append(WallSegment(wall_id=f"w_{next_id}", x0=w.x0, y0=w.y0, x1=w.x1, y1=w.y1))
            continue

        cuts.sort()
        cursor = 0.0
        for lo, hi in cuts:
            if lo - cursor >= min_piece_len:
                next_id += 1
                out.append(
                    WallSegment(
                        wall_id=f"w_{next_id}",
                        x0=round(w.x0 + cursor * ux, 2),
                        y0=round(w.y0 + cursor * uy, 2),
                        x1=round(w.x0 + lo * ux, 2),
                        y1=round(w.y0 + lo * uy, 2),
                    )
                )
            cursor = max(cursor, hi)
        if lw - cursor >= min_piece_len:
            next_id += 1
            out.append(
                WallSegment(
                    wall_id=f"w_{next_id}",
                    x0=round(w.x0 + cursor * ux, 2),
                    y0=round(w.y0 + cursor * uy, 2),
                    x1=w.x1,
                    y1=w.y1,
                )
            )
    return out


def trace_walls_from_vectors(
    vector_geometry: VectorGeometry,
    image_rgb: np.ndarray,
    *,
    pins: list[MapPin] | None = None,
    override_pixels_per_grid: int | None = None,
    wall_threshold: int = 95,
    erase_rects: list[tuple[int, int, int, int]] | None = None,
) -> tuple[list[WallSegment], list[Portal], GridInfo, np.ndarray]:
    """Build walls, portals, and grid directly from native PDF vector linework without raster thresholding."""
    h, w = image_rgb.shape[:2]
    if override_pixels_per_grid is not None and override_pixels_per_grid >= 8:
        grid_info = GridInfo(
            grid_type="square",
            pixels_per_grid=int(override_pixels_per_grid),
            offset_x=0.0,
            offset_y=0.0,
            confidence=1.0,
        )
    else:
        grid_info = detect_vector_grid(
            vector_geometry.grid_lines_x, vector_geometry.grid_lines_y
        ) or detect_grid(image_rgb)

    walls: list[WallSegment] = []
    for seg in vector_geometry.wall_segments:
        mx, my = 0.5 * (seg.x0 + seg.x1), 0.5 * (seg.y0 + seg.y1)
        if any(rx0 <= mx <= rx1 and ry0 <= my <= ry1 for rx0, ry0, rx1, ry1 in (erase_rects or [])):
            continue
        walls.append(
            WallSegment(
                wall_id=f"w_{len(walls) + 1}",
                x0=seg.x0,
                y0=seg.y0,
                x1=seg.x1,
                y1=seg.y1,
                door=seg.door,
                ds=seg.ds,
            )
        )

    portals = detect_portals(
        image_rgb,
        walls,
        grid_info,
        pins=pins,
        wall_threshold=wall_threshold,
        vector_door_hints=vector_geometry.door_segments,
    )
    walls = split_walls_for_portals(walls, portals)

    wall_mask = np.zeros((h, w), dtype=np.uint8)
    for seg in walls:
        cv2.line(
            wall_mask,
            (int(round(seg.x0)), int(round(seg.y0))),
            (int(round(seg.x1)), int(round(seg.y1))),
            255,
            thickness=3,
        )
    return walls, portals, grid_info, wall_mask


def trace_walls_and_portals(
    image_rgb: np.ndarray,
    *,
    pins: list[MapPin] | None = None,
    override_pixels_per_grid: int | None = None,
    wall_threshold: int = 95,
    wall_min_thickness: int = 3,
    hatch_suppression: bool = True,
    erase_rects: list[tuple[int, int, int, int]] | None = None,
    vector_geometry: VectorGeometry | None = None,
) -> tuple[list[WallSegment], list[Portal], GridInfo, np.ndarray]:
    """Detect grid, suppress grid lines, vectorize walls (preferring native PDF vectors when present), and extract portals."""
    if vector_geometry is not None and vector_geometry.has_vector_walls:
        return trace_walls_from_vectors(
            vector_geometry,
            image_rgb,
            pins=pins,
            override_pixels_per_grid=override_pixels_per_grid,
            wall_threshold=wall_threshold,
            erase_rects=erase_rects,
        )
    grid_info = detect_grid(image_rgb, override_pixels_per_grid=override_pixels_per_grid)
    wall_mask = extract_wall_mask(
        image_rgb,
        grid_info,
        wall_threshold=wall_threshold,
        wall_min_thickness=wall_min_thickness,
        hatch_suppression=hatch_suppression,
        erase_rects=erase_rects,
    )
    walls = vectorize_wall_mask(wall_mask)
    portals = detect_portals(
        image_rgb,
        walls,
        grid_info,
        pins=pins,
        wall_threshold=wall_threshold,
    )
    walls = split_walls_for_portals(walls, portals)
    return walls, portals, grid_info, wall_mask


def build_dd2vtt_payload(
    image_rgb: np.ndarray,
    walls: list[WallSegment],
    portals: list[Portal],
    grid_info: GridInfo,
    room_polygons: list[RoomPolygon] | None = None,
) -> dict[str, Any]:
    """Assemble Universal VTT (.dd2vtt) JSON matching ThreeHats/auto-wall schema."""
    h, w = image_rgb.shape[:2]
    ppg = max(1, int(grid_info.pixels_per_grid))

    los: list[list[dict[str, float]]] = []
    for wall in walls:
        if wall.door != 0:
            continue
        los.append(
            [
                {"x": round(wall.x0 / ppg, 4), "y": round(wall.y0 / ppg, 4)},
                {"x": round(wall.x1 / ppg, 4), "y": round(wall.y1 / ppg, 4)},
            ]
        )

    uvtt_portals: list[dict[str, Any]] = []
    for portal in portals:
        cx, cy = portal.center
        rot = math.atan2(portal.y1 - portal.y0, portal.x1 - portal.x0)
        uvtt_portals.append(
            {
                "position": {"x": round(cx / ppg, 4), "y": round(cy / ppg, 4)},
                "bounds": [
                    {"x": round(portal.x0 / ppg, 4), "y": round(portal.y0 / ppg, 4)},
                    {"x": round(portal.x1 / ppg, 4), "y": round(portal.y1 / ppg, 4)},
                ],
                "rotation": round(rot, 4),
                "closed": bool(portal.closed),
                "freestanding": bool(portal.freestanding),
            }
        )

    uvtt_lights: list[dict[str, Any]] = []
    for poly in room_polygons or []:
        for lt in poly.lights:
            if not (math.isfinite(lt.x) and math.isfinite(lt.y)):
                continue
            raw_color = lt.color.strip().lstrip("#").lower() if lt.color else ""
            uvtt_lights.append(
                {
                    "position": {"x": round(lt.x / ppg, 4), "y": round(lt.y / ppg, 4)},
                    "range": round(max(lt.dim, lt.bright, 1.0) / 5.0, 4),
                    "intensity": 0.8 if lt.bright > 0 else 0.5,
                    "color": raw_color or "ffaa33",
                    "shadows": True,
                }
            )

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    return {
        "format": 0.3,
        "resolution": {
            "map_origin": {
                "x": round(grid_info.offset_x / ppg, 4),
                "y": round(grid_info.offset_y / ppg, 4),
            },
            "map_size": {
                "x": round(w / ppg, 4),
                "y": round(h / ppg, 4),
            },
            "pixels_per_grid": ppg,
        },
        "line_of_sight": los,
        "objects_line_of_sight": [],
        "portals": uvtt_portals,
        "environment": {
            "baked_lighting": False,
            "ambient_light": "ffffffff",
        },
        "lights": uvtt_lights,
        "image": img_b64,
    }
