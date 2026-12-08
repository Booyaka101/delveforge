"""PDF ingestion, page rendering, embedded image extraction, and map candidate scoring."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image

from .models import DelveForgeError, MapCandidate
from .wall_trace import _fundamental_period, _thin_line_response


def open_pdf(pdf_path: str | Path) -> fitz.Document:
    """Open a PDF file with actionable error handling for missing, corrupt, or encrypted inputs."""
    path = Path(pdf_path)
    if not path.exists():
        raise DelveForgeError(f"PDF file not found: {path}")
    if not path.is_file():
        raise DelveForgeError(f"Expected a PDF file, got directory or non-file: {path}")
    if path.stat().st_size == 0:
        raise DelveForgeError(f"PDF file is empty (0 bytes): {path}")

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise DelveForgeError(f"Unable to open PDF '{path.name}': {exc}") from exc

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
