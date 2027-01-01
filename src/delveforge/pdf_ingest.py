"""PDF ingestion, page rendering, embedded image extraction, and map candidate scoring."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image

from .models import DelveForgeError, MapCandidate, VectorGeometry, WallSegment
from .wall_trace import (
    _fundamental_period,
    _merge_collinear_segments,
    _snap_wall_endpoints,
    _thin_line_response,
)


def open_pdf(pdf_path: str | Path) -> fitz.Document:
    """Open a PDF file with actionable error handling for missing, corrupt, or encrypted inputs."""
    path = Path(pdf_path)
    if not path.exists():
        raise DelveForgeError(f"PDF file not found: {path}")
    if not path.is_file():
        raise DelveForgeError(f"Expected a PDF file, got directory or non-file: {path}")
    if path.stat().st_size == 0:
        raise DelveForgeError(f"PDF file is empty (0 bytes): {path}")

    err_msg: str | None = None
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        err_msg = str(exc)
    if err_msg is not None:
        # Drop the PyMuPDF traceback frame so Windows releases corrupt PDF handles immediately.
        raise DelveForgeError(f"Unable to open PDF '{path.name}': {err_msg}") from None

    if doc.needs_pass:
        doc.close()
        raise DelveForgeError(
            f"PDF '{path.name}' is password-protected or encrypted. Unlock it before processing."
        )
    if len(doc) == 0:
        doc.close()
        raise DelveForgeError(f"PDF '{path.name}' has 0 pages.")
    return doc


def render_page(doc: fitz.Document, page_index: int, dpi: int = 150) -> np.ndarray:
    """Render a single PDF page to an RGB uint8 numpy array."""
    if page_index < 0 or page_index >= len(doc):
        raise DelveForgeError(f"Page index {page_index} out of range (0..{len(doc) - 1}).")
    page = doc[page_index]
    scale = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif pix.n == 1:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return arr.copy()


def _pixmap_to_rgb(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw embedded image bytes into an RGB uint8 numpy array."""
    try:
        from io import BytesIO

        with Image.open(BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except Exception:
        return None


def _estimate_grid_signal(gray: np.ndarray) -> float:
    """Return a normalized score in [0, 1] measuring square/hex grid periodicity."""
    h, w = gray.shape
    if min(h, w) < 128:
        return 0.0

    # Downscale very large images so candidate scoring stays fast (<5ms per image)
    scale = 1.0
    if max(h, w) > 1024:
        scale = 1024.0 / max(h, w)
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    thin = _thin_line_response(small)
    gx = thin.mean(axis=0)
    gy = thin.mean(axis=1)

    _, _, _, raw_x = _fundamental_period(gx, min_p=max(12, int(14 * scale)), max_p=max(40, int(180 * scale)))
    _, _, _, raw_y = _fundamental_period(gy, min_p=max(12, int(14 * scale)), max_p=max(40, int(180 * scale)))
    # Require periodicity on BOTH axes so prose lines (periodic only in Y) score near zero
    return float(np.clip(np.sqrt(max(0.0, raw_x * raw_y)) / 12.0, 0.0, 1.0))


def _estimate_scanned_text_density(gray: np.ndarray) -> float:
    """Estimate prose text line coverage on image-only pages without PDF text layer."""
    h, w = gray.shape
    if min(h, w) < 128:
        return 0.0
    small = cv2.resize(gray, (min(w, 600), max(64, int(h * min(w, 600) / w))))
    # Blur suppresses subtle paper/stone grain while keeping dark scanned prose lines crisp
    smooth = cv2.GaussianBlur(small, (3, 3), 0)
    dark_ink = (smooth < 150).astype(np.uint8)
    row_density = dark_ink.mean(axis=1)
    band = (row_density > 0.04) & (row_density < 0.40)
    thick_band = cv2.erode(band.astype(np.uint8).reshape(-1, 1), np.ones((4, 1), np.uint8)).ravel() > 0
    row_frac = float(thick_band.sum()) / max(1, small.shape[0])
    transitions = int(np.sum(np.abs(np.diff(thick_band.astype(np.int8)))))
    if transitions >= 16 and row_frac > 0.25:
        return min(1.0, row_frac)
    return min(0.15, row_frac * 0.3)


def score_map_candidate(image_rgb: np.ndarray, pdf_text_coverage: float = 0.0) -> tuple[float, dict[str, float]]:
    """Score how likely an image is to be a 2D top-down RPG battlemap."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    std = float(gray.std())
    if min(h, w) < 256 or std < 8.0:
        return 0.0, {"std": round(std, 2), "rejected": 1.0}

    grid_sig = _estimate_grid_signal(gray)

    # Structural wall / line density via Canny + dark-ink ratio
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())
    dark_ratio = float((gray < 75).mean())

    # Orthogonality: maps have strong horizontal + vertical edge energy
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    strong = mag > 35.0
    if strong.any():
        axis_aligned = (np.abs(gx[strong]) > 2.0 * np.abs(gy[strong])) | (
            np.abs(gy[strong]) > 2.0 * np.abs(gx[strong])
        )
        ortho_score = float(axis_aligned.mean())
    else:
        ortho_score = 0.0

    # Size & aspect bonus (battlemaps tend to be large, near-square or 4:3 / 16:9)
    area_mpx = min(1.0, (w * h) / (1024.0 * 1024.0))
    aspect = min(w, h) / max(w, h)
    size_score = 0.6 * area_mpx + 0.4 * aspect

    scanned_text = _estimate_scanned_text_density(gray) if pdf_text_coverage < 0.05 else 0.0
    text_pen = min(1.0, max(pdf_text_coverage * 1.4, scanned_text * 0.8))

    # Reasonable wall/edge sweet spot (neither blank nor noisy solid photo/wall-of-text)
    structure_score = min(1.0, edge_density * 9.0) * (1.0 - max(0.0, edge_density - 0.25) * 2.0)
    structure_score = max(0.0, structure_score)

    # Gate size/ortho bonuses on actual non-blank map structure so empty text pages do not outscore maps
    content_gate = min(1.0, structure_score * 5.0)
    score = (
        0.36 * grid_sig
        + 0.22 * ortho_score * content_gate
        + 0.26 * structure_score
        + 0.16 * size_score * content_gate
        + 0.08 * min(1.0, dark_ratio * 3.0)
        - 0.55 * text_pen
    )
    score = round(float(max(0.0, min(1.0, score))), 4)
    reasons = {
        "grid_signal": round(grid_sig, 4),
        "ortho_score": round(ortho_score, 4),
        "structure_score": round(structure_score, 4),
        "size_score": round(size_score, 4),
        "text_penalty": round(text_pen, 4),
    }
    return score, reasons


def page_text_coverage(page: fitz.Page, clip_rect: fitz.Rect | None = None) -> float:
    """Compute fraction of page (or clip_rect) area covered by selectable PDF text spans."""
    target = clip_rect if clip_rect is not None else page.rect
    target_area = max(1.0, float(target.width * target.height))
    covered = 0.0
    for block in page.get_text("blocks"):
        if len(block) < 7 or block[6] != 0:
            continue
        bx0, by0, bx1, by1 = block[:4]
        txt = str(block[4]).strip()
        if not txt:
            continue
        inter = target & fitz.Rect(bx0, by0, bx1, by1)
        if not inter.is_empty:
            covered += float(inter.width * inter.height)
    return min(1.0, covered / target_area)


def extract_embedded_images(doc: fitz.Document, page_index: int) -> list[dict[str, Any]]:
    """Extract embedded raster images >=256px from a PDF page with page bounding boxes."""
    page = doc[page_index]
    infos = page.get_image_info(xrefs=True)
    seen_xrefs: set[int] = set()
    items: list[dict[str, Any]] = []

    for info in infos:
        xref = int(info.get("xref", 0) or 0)
        if xref <= 0 or xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        try:
            extracted = doc.extract_image(xref)
        except Exception:
            continue
        if not extracted or not extracted.get("image"):
            continue
        rgb = _pixmap_to_rgb(extracted["image"])
        if rgb is None:
            continue
        h, w = rgb.shape[:2]
        if min(h, w) < 256:
            continue
        bbox = tuple(float(v) for v in info.get("bbox", (0.0, 0.0, page.rect.width, page.rect.height)))
        items.append(
            {
                "xref": xref,
                "rgb": rgb,
                "width": w,
                "height": h,
                "bbox_pdf": bbox,
                "digest": hashlib.sha1(extracted["image"]).hexdigest()[:12],
            }
        )
    return items


def ingest_pdf(
    pdf_path: str | Path,
    work_dir: str | Path,
    dpi: int = 150,
    min_score: float = 0.25,
) -> tuple[list[MapCandidate], dict[str, Any]]:
    """Scan a PDF, extract embedded and rendered map candidates, score them, and persist PNGs."""
    out_dir = Path(work_dir) / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("*.png"):
        old_png.unlink(missing_ok=True)

    doc = open_pdf(pdf_path)
    candidates: list[MapCandidate] = []
    seen_digests: set[str] = set()
    page_stats: list[dict[str, Any]] = []

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            p_text_cov = page_text_coverage(page)
            page_area = max(1.0, float(page.rect.width * page.rect.height))
            embedded = extract_embedded_images(doc, page_index)
            has_large_embedded_map = False

            for idx, item in enumerate(embedded):
                if item["digest"] in seen_digests:
                    continue
                seen_digests.add(item["digest"])
                bbox_rect = fitz.Rect(*item["bbox_pdf"])
                cov = page_text_coverage(page, bbox_rect)
                # Embedded battlemaps often hold baked numbers or small room text, so dampen overlap penalty
                score, reasons = score_map_candidate(item["rgb"], pdf_text_coverage=cov * 0.4)
                if (bbox_rect.get_area() / page_area) >= 0.25 and score >= 0.30:
                    has_large_embedded_map = True
                cid = f"p{page_index + 1}_emb{idx + 1}"
                img_path = out_dir / f"{cid}.png"
                Image.fromarray(item["rgb"]).save(img_path)
                candidates.append(
                    MapCandidate(
                        candidate_id=cid,
                        page_index=page_index,
                        source_kind="embedded",
                        width=item["width"],
                        height=item["height"],
                        score=score,
                        bbox_pdf=item["bbox_pdf"],
                        image_path=str(img_path),
                        reasons=reasons,
                    )
                )

            # Render full page as candidate for vector maps or full-page scanned maps without a dominant embedded raster
            if not has_large_embedded_map:
                rendered = render_page(doc, page_index, dpi=dpi)
                r_score, r_reasons = score_map_candidate(rendered, pdf_text_coverage=p_text_cov)
                if r_score >= min_score or not embedded:
                    cid = f"p{page_index + 1}_page"
                    img_path = out_dir / f"{cid}.png"
                    Image.fromarray(rendered).save(img_path)
                    candidates.append(
                        MapCandidate(
                            candidate_id=cid,
                            page_index=page_index,
                            source_kind="rendered_page",
                            width=int(rendered.shape[1]),
                            height=int(rendered.shape[0]),
                            score=r_score,
                            bbox_pdf=(0.0, 0.0, float(page.rect.width), float(page.rect.height)),
                            image_path=str(img_path),
                            reasons=r_reasons,
                        )
                    )

            page_stats.append(
                {
                    "page_index": page_index,
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                    "text_coverage": round(p_text_cov, 4),
                    "has_selectable_text": p_text_cov > 0.01,
                    "embedded_count": len(embedded),
                    "vector_drawing_count": len(page.get_drawings()),
                }
            )
    finally:
        doc.close()

    candidates.sort(key=lambda c: (-c.score, c.page_index, 0 if c.source_kind == "embedded" else 1))
    summary = {
        "pdf_path": str(Path(pdf_path).resolve()),
        "page_count": len(page_stats),
        "pages": page_stats,
        "candidate_count": len(candidates),
    }
    return candidates, summary


def _color_luma_and_chroma(color: Any) -> tuple[float, float] | None:
    """Return normalized (luma, chroma) in [0, 1] for a PyMuPDF stroke/fill color tuple."""
    if not color or not isinstance(color, (tuple, list)):
        return None
    if len(color) == 1:
        g = float(color[0])
        return (g, 0.0)
    if len(color) == 3:
        r, g, b = float(color[0]), float(color[1]), float(color[2])
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        chroma = max(r, g, b) - min(r, g, b)
        return (luma, chroma)
    if len(color) == 4:
        c, m, y, k = float(color[0]), float(color[1]), float(color[2]), float(color[3])
        r = (1.0 - c) * (1.0 - k)
        g = (1.0 - m) * (1.0 - k)
        b = (1.0 - y) * (1.0 - k)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        chroma = max(r, g, b) - min(r, g, b)
        return (luma, chroma)
    return None


def _is_structural_ink(
    color: Any,
    *,
    inverted_blueprint: bool,
    dark_luma_threshold: float,
) -> bool:
    """Return True if a vector stroke/fill color represents structural wall ink."""
    lc = _color_luma_and_chroma(color)
    if lc is None:
        return False
    luma, chroma = lc
    if inverted_blueprint:
        return luma >= (1.0 - dark_luma_threshold)
    # Dark neutral ink OR strong chromatic ink (e.g. TSR blue walls)
    return luma <= dark_luma_threshold or (chroma >= 0.25 and luma <= 0.65)


def _is_door_color(color: Any, *, inverted_blueprint: bool) -> bool:
    """Return True for chromatic door/wood/portal accents (e.g. brown/amber/crimson)."""
    lc = _color_luma_and_chroma(color)
    if lc is None:
        return False
    luma, chroma = lc
    if inverted_blueprint:
        return chroma >= 0.18 and luma >= 0.35
    return chroma >= 0.15 and 0.12 <= luma <= 0.72


def _tessellate_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    """Sample a cubic Bezier curve into a compact polyline."""
    pts: list[tuple[float, float]] = [p0]
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _clip_segment_to_bounds(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: float,
    height: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky clip of a 2D line segment to [0, width] x [0, height]."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0),
        (dx, width - x0),
        (-dy, y0),
        (dy, height - y0),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    if t1 < t0:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _extract_rect_bar_centerline(
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> tuple[float, float, float, float]:
    """Collapse an elongated filled wall/door rectangle onto its long-axis centerline."""
    rw = rx1 - rx0
    rh = ry1 - ry0
    if rw >= rh:
        my = 0.5 * (ry0 + ry1)
        return (rx0, my, rx1, my)
    mx = 0.5 * (rx0 + rx1)
    return (mx, ry0, mx, ry1)


def extract_pdf_vector_geometry(
    pdf_source: str | Path | fitz.Document,
    page_index: int,
    map_width: int,
    map_height: int,
    bbox_pdf: tuple[float, float, float, float] | None = None,
    *,
    min_wall_thickness_px: float = 3.0,
    max_wall_bar_px: float = 28.0,
    min_segment_len: float = 10.0,
    dark_luma_threshold: float = 0.55,
) -> VectorGeometry:
    """Extract structural walls, door hints, and grid lines natively via PyMuPDF page.get_drawings()."""
    close_doc = False
    if isinstance(pdf_source, fitz.Document):
        doc = pdf_source
    else:
        doc = open_pdf(pdf_source)
        close_doc = True

    try:
        if page_index < 0 or page_index >= len(doc):
            raise DelveForgeError(f"Page index {page_index} out of range (0..{len(doc) - 1}).")
        page = doc[page_index]
        drawings = page.get_drawings()
        if not drawings:
            return VectorGeometry(page_index=page_index, raw_drawing_count=0)

        bx0, by0, bx1, by1 = (
            bbox_pdf
            if bbox_pdf is not None
            else (0.0, 0.0, float(page.rect.width), float(page.rect.height))
        )
        bw_pdf = max(1e-6, bx1 - bx0)
        bh_pdf = max(1e-6, by1 - by0)
        sx = float(map_width) / bw_pdf
        sy = float(map_height) / bh_pdf
        s_avg = 0.5 * (sx + sy)
        target_rect = fitz.Rect(bx0, by0, bx1, by1)
        map_area = max(1.0, float(map_width * map_height))

        def _to_px(pt: Any) -> tuple[float, float]:
            return ((float(pt.x) - bx0) * sx, (float(pt.y) - by0) * sy)

        # Detect dark-blueprint vector maps from large dark background fill rects
        inverted_blueprint = False
        for d in drawings:
            fill = d.get("fill")
            rect = d.get("rect")
            if fill is None or rect is None:
                continue
            inter = target_rect & fitz.Rect(rect)
            if inter.is_empty:
                continue
            area_px = float(inter.width * sx * inter.height * sy)
            lc = _color_luma_and_chroma(fill)
            if area_px >= 0.45 * map_area and lc is not None and lc[0] < 0.30:
                inverted_blueprint = True
                break

        raw_walls: list[WallSegment] = []
        door_segments: list[tuple[float, float, float, float]] = []
        grid_x: list[float] = []
        grid_y: list[float] = []
        max_door_len = max(140.0, 0.22 * min(map_width, map_height))

        def _record_line(
            p0: tuple[float, float],
            p1: tuple[float, float],
            *,
            stroke_px: float,
            stroke_color: Any,
            is_dashed: bool,
            is_curve: bool = False,
        ) -> None:
            clipped = _clip_segment_to_bounds(p0[0], p0[1], p1[0], p1[1], float(map_width), float(map_height))
            if clipped is None:
                return
            cx0, cy0, cx1, cy1 = clipped
            length = math.hypot(cx1 - cx0, cy1 - cy0)
            if length < min_segment_len:
                return

            # Classify thin or faint axis-aligned hairlines as grid lines rather than structural walls
            is_thin = stroke_px < min_wall_thickness_px
            is_ink = _is_structural_ink(
                stroke_color,
                inverted_blueprint=inverted_blueprint,
                dark_luma_threshold=dark_luma_threshold,
            )
            if is_thin or not is_ink or is_dashed:
                if abs(cx1 - cx0) <= 1.25 and length >= 0.25 * map_height and not is_curve:
                    grid_x.append(round(0.5 * (cx0 + cx1), 2))
                    return
                if abs(cy1 - cy0) <= 1.25 and length >= 0.25 * map_width and not is_curve:
                    grid_y.append(round(0.5 * (cy0 + cy1), 2))
                    return
                # Shorter chromatic or thinner ink strokes / curves are door leaf or swing-arc hints
                if min_segment_len <= length <= max_door_len and (
                    _is_door_color(stroke_color, inverted_blueprint=inverted_blueprint)
                    or (is_ink and stroke_px >= 0.75)
                ):
                    door_segments.append((round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2)))
                return

            # Chromatic medium-width short strokes can also be drawn door leaves
            if (
                min_segment_len <= length <= max_door_len
                and _is_door_color(stroke_color, inverted_blueprint=inverted_blueprint)
                and stroke_px < min_wall_thickness_px * 1.6
            ):
                door_segments.append((round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2)))
                return

            raw_walls.append(
                WallSegment(
                    wall_id=f"vw_{len(raw_walls) + 1}",
                    x0=round(cx0, 2),
                    y0=round(cy0, 2),
                    x1=round(cx1, 2),
                    y1=round(cy1, 2),
                )
            )

        for d in drawings:
            d_rect = d.get("rect")
            if d_rect is not None:
                dr = fitz.Rect(d_rect)
                if dr.x1 < bx0 or dr.x0 > bx1 or dr.y1 < by0 or dr.y0 > by1:
                    continue
            stroke_opacity = d.get("stroke_opacity")
            fill_opacity = d.get("fill_opacity")
            stroke_color = d.get("color") if (stroke_opacity is None or float(stroke_opacity) >= 0.35) else None
            fill_color = d.get("fill") if (fill_opacity is None or float(fill_opacity) >= 0.35) else None
            width_pt = float(d.get("width") or 0.0)
            stroke_px = width_pt * s_avg
            dashes = str(d.get("dashes") or "").strip()
            is_dashed = bool(dashes and dashes != "[] 0")

            for item in d.get("items", []):
                op = item[0]
                if op == "l":
                    if stroke_color is not None and stroke_px > 0.0:
                        _record_line(
                            _to_px(item[1]),
                            _to_px(item[2]),
                            stroke_px=stroke_px,
                            stroke_color=stroke_color,
                            is_dashed=is_dashed,
                        )
                elif op == "re":
                    rect = item[1]
                    rx0 = (float(rect.x0) - bx0) * sx
                    ry0 = (float(rect.y0) - by0) * sy
                    rx1 = (float(rect.x1) - bx0) * sx
                    ry1 = (float(rect.y1) - by0) * sy
                    rw, rh = abs(rx1 - rx0), abs(ry1 - ry0)
                    short_side = min(rw, rh)
                    long_side = max(rw, rh)
                    # Skip full-page decorative border frames
                    if rw >= 0.96 * map_width and rh >= 0.96 * map_height:
                        continue

                    # Filled thin rectangles: either structural wall bars or door leaves
                    if fill_color is not None and long_side >= min_segment_len and short_side <= max_wall_bar_px:
                        aspect = long_side / max(1e-3, short_side)
                        if aspect >= 2.0:
                            cx0, cy0, cx1, cy1 = _extract_rect_bar_centerline(
                                min(rx0, rx1), min(ry0, ry1), max(rx0, rx1), max(ry0, ry1)
                            )
                            clipped = _clip_segment_to_bounds(
                                cx0, cy0, cx1, cy1, float(map_width), float(map_height)
                            )
                            if clipped is not None:
                                clen = math.hypot(clipped[2] - clipped[0], clipped[3] - clipped[1])
                                if clen >= min_segment_len:
                                    if (
                                        _is_door_color(fill_color, inverted_blueprint=inverted_blueprint)
                                        and clen <= max_door_len
                                    ):
                                        door_segments.append(tuple(round(v, 2) for v in clipped))  # type: ignore[arg-type]
                                        continue
                                    if short_side >= max(2.0, min_wall_thickness_px * 0.75) and _is_structural_ink(
                                        fill_color,
                                        inverted_blueprint=inverted_blueprint,
                                        dark_luma_threshold=dark_luma_threshold,
                                    ):
                                        raw_walls.append(
                                            WallSegment(
                                                wall_id=f"vw_{len(raw_walls) + 1}",
                                                x0=round(clipped[0], 2),
                                                y0=round(clipped[1], 2),
                                                x1=round(clipped[2], 2),
                                                y1=round(clipped[3], 2),
                                            )
                                        )
                                        continue
                                    # Very thin filled grid lines
                                    if short_side < min_wall_thickness_px:
                                        if rw < rh and clen >= 0.25 * map_height:
                                            grid_x.append(round(0.5 * (clipped[0] + clipped[2]), 2))
                                        elif rh < rw and clen >= 0.25 * map_width:
                                            grid_y.append(round(0.5 * (clipped[1] + clipped[3]), 2))
                                        continue

                    # Hollow stroked room rectangle -> emit 4 boundary edges
                    if stroke_color is not None and stroke_px > 0.0 and short_side > max_wall_bar_px * 0.5:
                        corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
                        for k in range(4):
                            _record_line(
                                corners[k],
                                corners[(k + 1) % 4],
                                stroke_px=stroke_px,
                                stroke_color=stroke_color,
                                is_dashed=is_dashed,
                            )
                elif op == "qu":
                    if stroke_color is not None and stroke_px > 0.0:
                        quad = item[1]
                        qpts = [_to_px(quad.ul), _to_px(quad.ur), _to_px(quad.lr), _to_px(quad.ll)]
                        for k in range(4):
                            _record_line(
                                qpts[k],
                                qpts[(k + 1) % 4],
                                stroke_px=stroke_px,
                                stroke_color=stroke_color,
                                is_dashed=is_dashed,
                            )
                elif op == "c":
                    if stroke_color is not None and stroke_px > 0.0:
                        p0, p1, p2, p3 = _to_px(item[1]), _to_px(item[2]), _to_px(item[3]), _to_px(item[4])
                        chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
                        if stroke_px < min_wall_thickness_px and min_segment_len <= chord <= max_door_len:
                            # Door swing arc hint: record chord as door candidate
                            clipped = _clip_segment_to_bounds(
                                p0[0], p0[1], p3[0], p3[1], float(map_width), float(map_height)
                            )
                            if clipped is not None:
                                door_segments.append(tuple(round(v, 2) for v in clipped))  # type: ignore[arg-type]
                        elif stroke_px >= min_wall_thickness_px and _is_structural_ink(
                            stroke_color,
                            inverted_blueprint=inverted_blueprint,
                            dark_luma_threshold=dark_luma_threshold,
                        ):
                            poly_pts = _tessellate_cubic_bezier(p0, p1, p2, p3, steps=8)
                            for k in range(len(poly_pts) - 1):
                                _record_line(
                                    poly_pts[k],
                                    poly_pts[k + 1],
                                    stroke_px=stroke_px,
                                    stroke_color=stroke_color,
                                    is_dashed=is_dashed,
                                    is_curve=True,
                                )

        cleaned_walls = _snap_wall_endpoints(raw_walls, snap_tol=2.5)
        merged_walls = _merge_collinear_segments(cleaned_walls, angle_tol_deg=3.0, gap_tol=3.0)

        return VectorGeometry(
            page_index=page_index,
            wall_segments=merged_walls,
            door_segments=door_segments,
            grid_lines_x=sorted(set(grid_x)),
            grid_lines_y=sorted(set(grid_y)),
            raw_drawing_count=len(drawings),
        )
    finally:
        if close_doc:
            doc.close()


def extract_pdf_map_labels(
    pdf_source: str | Path | fitz.Document,
    page_index: int,
    map_width: int,
    map_height: int,
    bbox_pdf: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Extract selectable PDF room/secret/trap labels mapped to map pixel bounding boxes."""
    import re

    token_re = re.compile(r"^(?:[1-9]\d{0,2}[A-F]?|[ST]\d{0,2})$")
    close_doc = False
    if isinstance(pdf_source, fitz.Document):
        doc = pdf_source
    else:
        doc = open_pdf(pdf_source)
        close_doc = True

    try:
        if page_index < 0 or page_index >= len(doc):
            return []
        page = doc[page_index]
        bx0, by0, bx1, by1 = (
            bbox_pdf
            if bbox_pdf is not None
            else (0.0, 0.0, float(page.rect.width), float(page.rect.height))
        )
        sx = float(map_width) / max(1e-6, bx1 - bx0)
        sy = float(map_height) / max(1e-6, by1 - by0)

        labels: list[dict[str, Any]] = []
        for word in page.get_text("words"):
            if len(word) < 5:
                continue
            wx0, wy0, wx1, wy1, raw_txt = float(word[0]), float(word[1]), float(word[2]), float(word[3]), str(word[4])
            tok = raw_txt.strip(" .,:;()[]").upper()
            if not token_re.match(tok):
                continue
            if wx1 < bx0 or wx0 > bx1 or wy1 < by0 or wy0 > by1:
                continue
            px0 = max(0, int(math.floor((wx0 - bx0) * sx)) - 2)
            py0 = max(0, int(math.floor((wy0 - by0) * sy)) - 2)
            px1 = min(map_width, int(math.ceil((wx1 - bx0) * sx)) + 2)
            py1 = min(map_height, int(math.ceil((wy1 - by0) * sy)) + 2)
            if px1 - px0 < 4 or py1 - py0 < 4:
                continue
            labels.append(
                {
                    "token": tok,
                    "score": 0.99,
                    "bbox": (px0, py0, px1, py1),
                    "badged": True,
                }
            )
        return labels
    finally:
        if close_doc:
            doc.close()
