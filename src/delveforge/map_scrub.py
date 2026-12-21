"""Map token localization, SAM2/morphological masking, and LaMa/Telea inpainting."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import MapPin, RoomEntry

_VALID_TOKEN_RE = re.compile(r"^(?:[1-9]\d{0,2}[A-F]?|[ST]\d{0,2})$")
_LAMA_CACHE: dict[str, Any] = {}
_PADDLE_REC_CACHE: Any = None
_SAM2_CACHE: dict[str, tuple[Any, Any, str]] = {}


def _normalize_patch_binary(bin_patch: np.ndarray, size: tuple[int, int] = (24, 32)) -> np.ndarray | None:
    """Crop a binary glyph mask tightly and center it inside a normalized floating template."""
    ys, xs = np.where(bin_patch > 0)
    if ys.size < 8:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = bin_patch[y0:y1, x0:x1]
    ch, cw = crop.shape
    tw, th = size
    # Preserve aspect ratio with 2px margin so thin '1' isn't stretched into a solid rectangle
    scale = min((tw - 4) / max(1, cw), (th - 4) / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop.astype(np.float32), (nw, nh), interpolation=interp)
    canvas = np.zeros((th, tw), dtype=np.float32)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized > 0.35).astype(np.float32)
    vec = canvas - canvas.mean()
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6:
        return None
    return vec / norm


def _build_glyph_templates() -> list[tuple[str, np.ndarray]]:
    """Build a multi-font normalized binary glyph template bank for digits and S/T markers."""
    templates: list[tuple[str, np.ndarray]] = []
    target_chars = list("0123456789ABCDEFST")

    # OpenCV Hershey variants (covers clean vector/CAD maps)
    cv_fonts = [
        (cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2),
        (cv2.FONT_HERSHEY_DUPLEX, 0.9, 2),
        (cv2.FONT_HERSHEY_TRIPLEX, 0.9, 2),
        (cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3),
    ]
    for ch in target_chars:
        for font_id, fscale, thick in cv_fonts:
            canvas = np.zeros((64, 64), dtype=np.uint8)
            cv2.putText(canvas, ch, (12, 48), font_id, fscale, 255, thick, cv2.LINE_AA)
            vec = _normalize_patch_binary((canvas > 90).astype(np.uint8))
            if vec is not None:
                templates.append((ch, vec))

    # PIL / TrueType fonts (covers printed PDF and synthetic PIL fonts)
    pil_font_candidates = [
        "arial.ttf",
        "arialbd.ttf",
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/georgia.ttf",
    ]
    loaded_fonts: list[Any] = []
    for fp in pil_font_candidates:
        for fsz in (22, 30):
            try:
                loaded_fonts.append(ImageFont.truetype(fp, fsz))
            except Exception:
                pass
    try:
        loaded_fonts.append(ImageFont.load_default(size=24))
    except Exception:
        loaded_fonts.append(ImageFont.load_default())

    for ch in target_chars:
        for fnt in loaded_fonts:
            im = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(im).text((16, 12), ch, fill=255, font=fnt)
            arr = np.asarray(im, dtype=np.uint8)
            vec = _normalize_patch_binary((arr > 80).astype(np.uint8))
            if vec is not None:
                templates.append((ch, vec))
    return templates


_GLYPH_TEMPLATES: list[tuple[str, np.ndarray]] | None = None


def _get_glyph_templates() -> list[tuple[str, np.ndarray]]:
    global _GLYPH_TEMPLATES
    if _GLYPH_TEMPLATES is None:
        _GLYPH_TEMPLATES = _build_glyph_templates()
    return _GLYPH_TEMPLATES


def _match_single_glyph(bin_patch: np.ndarray) -> tuple[str, float]:
    """Match a binary foreground character crop against the normalized template bank."""
    vec = _normalize_patch_binary(bin_patch)
    if vec is None:
        return "", 0.0

    best_ch = ""
    best_score = -1.0
    for ch, tmpl in _get_glyph_templates():
        score = float(np.sum(vec * tmpl))
        if score > best_score:
            best_score = score
            best_ch = ch
    return best_ch, max(0.0, best_score)


def _extract_badge_regions(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find circular room-key badges (filled white/dark discs with contrast border)."""
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    boxes: list[tuple[int, int, int, int]] = []

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=24,
        param1=90,
        param2=28,
        minRadius=9,
        maxRadius=42,
    )
    if circles is not None:
        for cx, cy, r in circles[0]:
            x0 = max(0, int(round(cx - r)))
            y0 = max(0, int(round(cy - r)))
            x1 = min(w, int(round(cx + r)))
            y1 = min(h, int(round(cy + r)))
            if x1 - x0 >= 14 and y1 - y0 >= 14:
                boxes.append((x0, y0, x1, y1))

    # Also catch square/rounded badges or sharp high-contrast discs missed by HoughCircles
    edges = cv2.Canny(blurred, 60, 170)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 150 or area > 6400:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (14 <= bw <= 84 and 14 <= bh <= 84):
            continue
        aspect = bw / max(1, bh)
        if not (0.65 <= aspect <= 1.55):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perim * perim)
        if circularity >= 0.58:
            boxes.append((x, y, x + bw, y + bh))
    return boxes


def _read_badge_text(gray: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float]:
    """Recognize characters inside a badge bounding box."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    inset_x = max(2, int(bw * 0.16))
    inset_y = max(2, int(bh * 0.16))
    crop = gray[y0 + inset_y : max(y0 + inset_y + 2, y1 - inset_y), x0 + inset_x : max(x0 + inset_x + 2, x1 - inset_x)]
    if crop.size == 0 or min(crop.shape) < 6:
        return "", 0.0

    # Determine foreground polarity from border vs interior median
    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
    bg = float(np.median(border))
    fg_dark = (bg - crop.astype(np.float32)) > 35.0
    fg_light = (crop.astype(np.float32) - bg) > 35.0
    fg = fg_dark if fg_dark.sum() >= fg_light.sum() else fg_light
    if fg.sum() < 8:
        return "", 0.0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    ch_crop, cw_crop = crop.shape
    parts: list[tuple[int, str, float]] = []
    for i in range(1, num):
        cx, cy, cw, ch, area = [int(v) for v in stats[i]]
        if area < 8 or ch < 6 or cw < 2:
            continue
        # Reject hatch strokes or wall fragments spanning across the padded crop borders
        if (cx <= 0 and cx + cw >= cw_crop) or (cy <= 0 and cy + ch >= ch_crop):
            continue
        comp_mask = (labels[cy : cy + ch, cx : cx + cw] == i).astype(np.uint8)
        ch_match, score = _match_single_glyph(comp_mask)
        if ch_match and score >= 0.58:
            parts.append((cx, ch_match, score))
    if not parts:
        return "", 0.0
    parts.sort(key=lambda p: p[0])
    token = "".join(p[1] for p in parts)
    avg_score = float(sum(p[2] for p in parts) / len(parts))
    return token, avg_score


def _detect_bare_glyph_candidates(
    gray: np.ndarray,
    exclude_boxes: list[tuple[int, int, int, int]],
) -> list[dict[str, Any]]:
    """Detect isolated bare numbers/letters printed directly on floor textures without badges."""
    h, w = gray.shape
    scale = max(1.0, min(2.6, max(h, w) / 1200.0))
    med_k = min(99, max(31, int(round(31 * scale)) | 1))
    max_ch = int(round(60 * scale))
    max_cw = int(round(48 * scale))
    max_area = int(round(1800 * scale * scale))

    med = cv2.medianBlur(gray, med_k)
    diff_dark = med.astype(np.int16) - gray.astype(np.int16)
    diff_light = gray.astype(np.int16) - med.astype(np.int16)

    raw_glyphs: list[dict[str, Any]] = []
    for pol, diff in (("dark", diff_dark), ("light", diff_light)):
        fg = (diff > 45).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        for i in range(1, num):
            x, y, cw, ch, area = [int(v) for v in stats[i]]
            if not (10 <= ch <= max_ch and 3 <= cw <= max_cw):
                continue
            if area < 14 or area > max_area:
                continue
            aspect = cw / max(1, ch)
            if not (0.14 <= aspect <= 1.3):
                continue
            fill = area / max(1, cw * ch)
            if not (0.12 <= fill <= 0.88):
                continue

            # Skip components already covered inside a detected badge
            cx, cy = x + cw * 0.5, y + ch * 0.5
            if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in exclude_boxes):
                continue

            # Reject pixels that sit directly on a long continuous wall or grid line
            pad = 4
            px0, py0 = max(0, x - pad), max(0, y - pad)
            px1, py1 = min(w, x + cw + pad), min(h, y + ch + pad)
            local_diff = diff[py0:py1, px0:px1] > 45
            border_hits = (
                local_diff[0, :].sum()
                + local_diff[-1, :].sum()
                + local_diff[:, 0].sum()
                + local_diff[:, -1].sum()
            )
            if border_hits > (cw + ch) * 0.6:
                continue

            comp_mask = (labels[y : y + ch, x : x + cw] == i).astype(np.uint8)
            ch_match, score = _match_single_glyph(comp_mask)
            if not ch_match or score < 0.50:
                continue
            raw_glyphs.append(
                {
                    "char": ch_match,
                    "score": score,
                    "polarity": pol,
                    "bbox": (x, y, x + cw, y + ch),
                }
            )

    # Merge horizontally adjacent characters (e.g., '1' + 'A' -> '1A', '1' + '2' -> '12')
    raw_glyphs.sort(key=lambda g: (g["bbox"][0], g["bbox"][1]))
    used = [False] * len(raw_glyphs)
    merged: list[dict[str, Any]] = []
    for idx, g in enumerate(raw_glyphs):
        if used[idx]:
            continue
        used[idx] = True
        group = [g]
        gx0, gy0, gx1, gy1 = g["bbox"]
        gh = gy1 - gy0
        gcy = 0.5 * (gy0 + gy1)
        for jdx in range(idx + 1, len(raw_glyphs)):
            if used[jdx]:
                continue
            nxt = raw_glyphs[jdx]
            if nxt["polarity"] != g["polarity"]:
                continue
            nx0, ny0, nx1, ny1 = nxt["bbox"]
            nh = ny1 - ny0
            ncy = 0.5 * (ny0 + ny1)
            gap = nx0 - gx1
            if -2 <= gap <= max(gh, nh) * 0.65 and abs(ncy - gcy) <= max(gh, nh) * 0.4 and 0.55 <= nh / max(1, gh) <= 1.8:
                used[jdx] = True
                group.append(nxt)
                gx1 = max(gx1, nx1)
                gy0 = min(gy0, ny0)
                gy1 = max(gy1, ny1)

        token = "".join(item["char"] for item in group)
        avg_score = float(sum(item["score"] for item in group) / len(group))
        merged.append({"token": token, "score": avg_score, "bbox": (gx0, gy0, gx1, gy1), "badged": False})
    return merged


def _verify_with_paddle_ocr(
    image_rgb: np.ndarray,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Optionally verify/refine ambiguous glyph candidates using PaddleOCR TextRecognition."""
    global _PADDLE_REC_CACHE
    try:
        if _PADDLE_REC_CACHE is None:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import TextRecognition

            _PADDLE_REC_CACHE = TextRecognition()
        rec = _PADDLE_REC_CACHE
    except Exception:
        return candidates

    h, w = image_rgb.shape[:2]
    for cand in candidates:
        x0, y0, x1, y1 = cand["bbox"]
        pad = 6
        crop = image_rgb[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)]
        if crop.size == 0:
            continue
        up = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
        up_bgr = cv2.cvtColor(up, cv2.COLOR_RGB2BGR)
        try:
            res = rec.predict(up_bgr)
            if not res:
                continue
            item = res[0]
            payload = item.json.get("res", item.json) if hasattr(item, "json") else item
            if not isinstance(payload, dict):
                payload = dict(item) if hasattr(item, "keys") else {}
            txt = str(payload.get("rec_text", "")).strip().upper()
            score = float(payload.get("rec_score", 0.0))
            if txt and _VALID_TOKEN_RE.match(txt) and score >= 0.7:
                cand["token"] = txt
                cand["score"] = max(cand["score"], score)
        except Exception:
            continue
    return candidates


def detect_map_tokens(
    image_rgb: np.ndarray,
    rooms: list[RoomEntry] | None = None,
    *,
    use_ocr: bool = False,
    custom_detector: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
    extra_candidates: list[dict[str, Any]] | None = None,
) -> list[MapPin]:
    """Detect printed room numbers, S (secret), and T (trap) labels on a 2D map image."""
    room_map: dict[str, RoomEntry] = {r.room_id.upper(): r for r in (rooms or [])}

    if custom_detector is not None:
        raw_cands = custom_detector(image_rgb)
    else:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        badge_boxes = _extract_badge_regions(gray)
        raw_cands = list(extra_candidates or [])
        used_badge_boxes: list[tuple[int, int, int, int]] = []
        for box in badge_boxes:
            token, score = _read_badge_text(gray, box)
            if token and _VALID_TOKEN_RE.match(token):
                used_badge_boxes.append(box)
                raw_cands.append({"token": token, "score": score, "bbox": box, "badged": True})

        raw_cands.extend(_detect_bare_glyph_candidates(gray, used_badge_boxes))
        if use_ocr and raw_cands:
            raw_cands = _verify_with_paddle_ocr(image_rgb, raw_cands)

    # Non-maximum suppression by center proximity
    raw_cands.sort(key=lambda c: (1 if c.get("badged") else 0, c["score"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for c in raw_cands:
        token = str(c["token"]).strip().upper()
        if not _VALID_TOKEN_RE.match(token):
            continue
        is_known = (
            token in room_map
            or (token.isdigit() and token.zfill(2) in room_map)
            or (token in {"S", "T"} and any(k.startswith(token) for k in room_map))
        )
        min_conf = 0.50 if is_known else 0.72
        if float(c["score"]) < min_conf:
            continue
        x0, y0, x1, y1 = [int(v) for v in c["bbox"]]
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if any(((cx - (k["bbox"][0] + k["bbox"][2]) * 0.5) ** 2 + (cy - (k["bbox"][1] + k["bbox"][3]) * 0.5) ** 2) < 18 ** 2 for k in kept):
            continue
        kept.append({"token": token, "score": float(c["score"]), "bbox": (x0, y0, x1, y1)})

    pins: list[MapPin] = []
    for idx, k in enumerate(kept):
        token = k["token"]
        x0, y0, x1, y1 = k["bbox"]
        cx, cy = round((x0 + x1) * 0.5, 2), round((y0 + y1) * 0.5, 2)
        linked_room = room_map.get(token)
        if linked_room is None and token.isdigit():
            linked_room = room_map.get(token.zfill(2)) or room_map.get(token.lstrip("0") or token)
        if linked_room is None and token in {"S", "T"}:
            pref_matches = [r for key, r in room_map.items() if key.startswith(token)]
            if len(pref_matches) == 1:
                linked_room = pref_matches[0]

        target_room_id = linked_room.room_id if linked_room is not None else token
        if token.startswith("S"):
            kind = "secret"
            title = linked_room.title if linked_room is not None else "Secret Door"
            entry_id = linked_room.entry_id if linked_room is not None else ""
        elif token.startswith("T"):
            kind = "trap"
            title = linked_room.title if linked_room is not None else "Trap"
            entry_id = linked_room.entry_id if linked_room is not None else ""
        elif linked_room is not None:
            kind = "room"
            title = linked_room.title
            entry_id = linked_room.entry_id
        else:
            kind = "room"
            title = f"Area {token}"
            entry_id = ""
        pins.append(
            MapPin(
                pin_id=f"pin_{idx + 1}",
                label=token,
                room_id=target_room_id,
                kind=kind,  # type: ignore[arg-type]
                x=cx,
                y=cy,
                bbox=(x0, y0, x1, y1),
                confidence=round(k["score"], 4),
                title=title,
                entry_id=entry_id,
            )
        )
    return pins


def _morphological_token_mask(image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Build an accurate foreground binary mask for a single token bbox without neural weights."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    x0, y0, x1, y1 = bbox
    pad = 4
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = gray[ry0:ry1, rx0:rx1]

    mask = np.zeros((h, w), dtype=np.uint8)
    if crop.size == 0:
        return mask

    # Estimate surrounding floor intensity from a ring outside the bbox
    sx0, sy0 = max(0, rx0 - 10), max(0, ry0 - 10)
    sx1, sy1 = min(w, rx1 + 10), min(h, ry1 + 10)
    surr = gray[sy0:sy1, sx0:sx1]
    bg_val = float(np.median(surr))

    diff = np.abs(crop.astype(np.float32) - bg_val)
    local_fg = (diff > 24.0).astype(np.uint8) * 255

    # Include the inner region if this looks like a solid-filled circular badge
    if (local_fg > 0).mean() < 0.15:
        local_fg[pad : max(pad + 1, local_fg.shape[0] - pad), pad : max(pad + 1, local_fg.shape[1] - pad)] = 255

    mask[ry0:ry1, rx0:rx1] = local_fg
    return mask


class _Sam2Masker:
    """Lazy Sam2Model / Sam2Processor wrapper reusing cached weights and single-pass image embeddings."""

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-large") -> None:
        self.model_id = model_id
        self._proc: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        cached = _SAM2_CACHE.get(self.model_id)
        if cached is not None:
            self._proc, self._model, self._device = cached
            return
        import torch
        from transformers import Sam2Model, Sam2Processor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._proc = Sam2Processor.from_pretrained(self.model_id)
        self._model = Sam2Model.from_pretrained(self.model_id).to(self._device)
        self._model.eval()
        _SAM2_CACHE[self.model_id] = (self._proc, self._model, self._device)

    def segment_pins(self, image_rgb: np.ndarray, pins: list[MapPin]) -> np.ndarray:
        import torch

        self._load()
        h, w = image_rgb.shape[:2]
        full_mask = np.zeros((h, w), dtype=np.uint8)
        pil_img = Image.fromarray(image_rgb)
        base_inputs = self._proc(images=pil_img, return_tensors="pt").to(self._device)
        with torch.no_grad():
            img_embeddings = self._model.get_image_embeddings(base_inputs["pixel_values"])

        for pin in pins:
            x0, y0, x1, y1 = pin.bbox
            box_area = max(1, (x1 - x0) * (y1 - y0))
            pad = 6
            box = [max(0, x0 - pad), max(0, y0 - pad), min(w - 1, x1 + pad), min(h - 1, y1 + pad)]
            inputs = self._proc(
                images=pil_img,
                input_points=[[[[float(pin.x), float(pin.y)]]]],
                input_labels=[[[1]]],
                input_boxes=[[box]],
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                out = self._model(
                    image_embeddings=img_embeddings,
                    input_points=inputs["input_points"],
                    input_labels=inputs["input_labels"],
                    input_boxes=inputs["input_boxes"],
                )
            masks = self._proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])
            ious = out.iou_scores.squeeze().detach().cpu().numpy()
            order = np.argsort(-ious) if ious.ndim >= 1 else [0]
            chosen: np.ndarray | None = None
            for cand_idx in order:
                m = (masks[0][0, int(cand_idx)].numpy() > 0).astype(np.uint8) * 255
                area = int((m > 0).sum())
                if 0.25 * box_area <= area <= 4.5 * box_area:
                    chosen = m
                    break
            if chosen is None:
                chosen = _morphological_token_mask(image_rgb, pin.bbox)
            full_mask = np.maximum(full_mask, chosen)
        return full_mask

    def close(self) -> None:
        self._model = None
        self._proc = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_inpaint_mask(
    image_rgb: np.ndarray,
    pins: list[MapPin],
    *,
    use_sam2: bool = False,
    dilate_px: int = 4,
    extra_erase_rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Build a dilated binary inpainting mask covering all detected map labels."""
    h, w = image_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if pins:
        if use_sam2:
            masker = _Sam2Masker()
            try:
                mask = masker.segment_pins(image_rgb, pins)
            finally:
                masker.close()
        else:
            for pin in pins:
                m = _morphological_token_mask(image_rgb, pin.bbox)
                mask = np.maximum(mask, m)

    for rx0, ry0, rx1, ry1 in extra_erase_rects or []:
        cx0, cy0 = max(0, int(rx0)), max(0, int(ry0))
        cx1, cy1 = min(w, int(rx1)), min(h, int(ry1))
        if cx1 > cx0 and cy1 > cy0:
            mask[cy0:cy1, cx0:cx1] = 255

    if dilate_px > 0 and np.any(mask > 0):
        k = max(3, dilate_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


_BIG_LAMA_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)


def _load_lama_runner() -> tuple[str, Any] | None:
    """Cache SimpleLama or TorchScript Big-LaMa once per process for fast interactive scrubbing."""
    if "runner" in _LAMA_CACHE:
        return _LAMA_CACHE["runner"]

    try:
        from simple_lama_inpainting import SimpleLama

        runner = ("simple", SimpleLama())
        _LAMA_CACHE["runner"] = runner
        return runner
    except ImportError:
        pass
    except Exception:
        return None

    try:
        import torch

        ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
        if not ckpt.exists():
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(_BIG_LAMA_URL, str(ckpt), progress=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.jit.load(str(ckpt), map_location=device)
        model.eval()
        runner = ("jit", (model, device, torch))
        _LAMA_CACHE["runner"] = runner
        return runner
    except Exception:
        return None


def _run_lama_patch(runner: tuple[str, Any], patch_rgb: np.ndarray, patch_mask: np.ndarray) -> np.ndarray | None:
    """Execute cached Big-LaMa model on a single image patch."""
    ph, pw = patch_rgb.shape[:2]
    kind, handle = runner
    try:
        if kind == "simple":
            res_pil = handle(Image.fromarray(patch_rgb), Image.fromarray(patch_mask).convert("L"))
            return np.asarray(res_pil.convert("RGB"), dtype=np.uint8)[:ph, :pw]

        model, device, torch = handle
        pad_h = (8 - ph % 8) % 8
        pad_w = (8 - pw % 8) % 8
        img_chw = np.transpose(patch_rgb.astype(np.float32) / 255.0, (2, 0, 1))
        msk_chw = (patch_mask.astype(np.float32) > 0)[None, :, :]
        if pad_h or pad_w:
            img_chw = np.pad(img_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
            msk_chw = np.pad(msk_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
        t_img = torch.from_numpy(img_chw).unsqueeze(0).to(device)
        t_msk = torch.from_numpy(msk_chw.astype(np.float32)).unsqueeze(0).to(device)
        with torch.inference_mode():
            pred = model(t_img, t_msk)[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.clip(pred * 255.0, 0, 255).astype(np.uint8)[:ph, :pw]
    except Exception:
        return None


def _merged_mask_rois(mask: np.ndarray, h: int, w: int) -> list[tuple[int, int, int, int]]:
    """Group masked components into context-padded ROIs to keep 4K inference fast and bounded."""
    num, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    boxes: list[list[int]] = []
    for i in range(1, num):
        x, y, bw, bh, _ = [int(v) for v in stats[i]]
        pad = max(96, bw, bh)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, max(x + bw + pad, x0 + 160))
        y1 = min(h, max(y + bh + pad, y0 + 160))
        if x1 - x0 < 160:
            x0 = max(0, x1 - 160)
        if y1 - y0 < 160:
            y0 = max(0, y1 - 160)
        boxes.append([x0, y0, x1, y1])

    changed = True
    while changed and len(boxes) > 1:
        changed = False
        merged: list[list[int]] = []
        for box in boxes:
            hit = False
            for mbox in merged:
                if not (box[2] < mbox[0] or box[0] > mbox[2] or box[3] < mbox[1] or box[1] > mbox[3]):
                    mbox[0] = min(mbox[0], box[0])
                    mbox[1] = min(mbox[1], box[1])
                    mbox[2] = max(mbox[2], box[2])
                    mbox[3] = max(mbox[3], box[3])
                    hit = True
                    changed = True
                    break
            if not hit:
                merged.append(box)
        boxes = merged
    return [(b[0], b[1], b[2], b[3]) for b in boxes]


def _run_lama_inpaint(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Run Big-LaMa via cached SimpleLama or TorchScript loader on context-padded ROIs."""
    runner = _load_lama_runner()
    if runner is None:
        return None
    h, w = image_rgb.shape[:2]
    rois = _merged_mask_rois(mask, h, w)
    if not rois:
        return image_rgb.copy()

    total_roi_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rois)
    if max(h, w) <= 1024 and total_roi_area > 0.55 * h * w:
        return _run_lama_patch(runner, image_rgb, mask)

    out = image_rgb.copy()
    for x0, y0, x1, y1 in rois:
        patch_out = _run_lama_patch(runner, image_rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1])
        if patch_out is None:
            return None
        local_fg = mask[y0:y1, x0:x1] > 0
        out[y0:y1, x0:x1][local_fg] = patch_out[local_fg]
    return out


def build_stroke_mask(
    shape_hw: tuple[int, int],
    *,
    strokes: list[tuple[float, float, float]] | None = None,
    rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Rasterize circular brush strokes (x, y, radius) and rectangles into a binary uint8 mask."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    for sx, sy, sr in strokes or []:
        cx = int(round(sx))
        cy = int(round(sy))
        rad = max(2, int(round(sr)))
        cv2.circle(mask, (cx, cy), rad, 255, thickness=-1)
    for rx0, ry0, rx1, ry1 in rects or []:
        cx0 = max(0, int(min(rx0, rx1)))
        cy0 = max(0, int(min(ry0, ry1)))
        cx1 = min(w, int(max(rx0, rx1)))
        cy1 = min(h, int(max(ry0, ry1)))
        if cx1 > cx0 and cy1 > cy0:
            mask[cy0:cy1, cx0:cx1] = 255
    return mask


def inpaint_map(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    use_lama: bool = False,
) -> tuple[np.ndarray, str]:
    """Inpaint masked label regions via Big-LaMa (if enabled & available) or OpenCV Telea."""
    if not np.any(mask > 0):
        return image_rgb.copy(), "none"

    if use_lama:
        lama_out = _run_lama_inpaint(image_rgb, mask)
        if lama_out is not None:
            # Composite strictly inside mask so walls and unmasked floor stay bit-exact
            out = image_rgb.copy()
            fg = mask > 0
            out[fg] = lama_out[fg]
            return out, "lama"

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Match surrounding floor texture grain inside each masked region so Telea does not leave flat smudges
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    rng = np.random.default_rng(0)
    h, w = mask.shape
    for i in range(1, num):
        x, y, bw, bh, _ = [int(v) for v in stats[i]]
        rx0, ry0 = max(0, x - 14), max(0, y - 14)
        rx1, ry1 = min(w, x + bw + 14), min(h, y + bh + 14)
        ring_mask = (mask[ry0:ry1, rx0:rx1] == 0)
        if ring_mask.sum() < 16:
            continue
        ring_vals = gray[ry0:ry1, rx0:rx1][ring_mask]
        med = float(np.median(ring_vals))
        # Exclude wall/grid outliers when estimating surrounding floor texture variance
        clean_floor = ring_vals[np.abs(ring_vals - med) <= 18.0]
        if clean_floor.size < 12:
            continue
        floor_std = float(np.std(clean_floor))
        if floor_std > 1.5:
            comp_fg = labels[ry0:ry1, rx0:rx1] == i
            noise = rng.normal(0.0, floor_std * 0.9, size=(ry1 - ry0, rx1 - rx0, 1)).astype(np.float32)
            inpainted_rgb[ry0:ry1, rx0:rx1][comp_fg] += noise[comp_fg]

    inpainted_u8 = np.clip(inpainted_rgb, 0, 255).astype(np.uint8)
    out = image_rgb.copy()
    fg = mask > 0
    out[fg] = inpainted_u8[fg]
    return out, "telea"


def scrub_map(
    image_rgb: np.ndarray,
    rooms: list[RoomEntry] | None = None,
    *,
    use_ocr: bool = False,
    use_sam2: bool = False,
    use_lama: bool = False,
    dilate_px: int = 4,
    extra_erase_rects: list[tuple[int, int, int, int]] | None = None,
    custom_detector: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
    extra_candidates: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[MapPin], np.ndarray, str]:
    """Full map scrubbing step: detect pins -> build mask -> inpaint player_map."""
    pins = detect_map_tokens(
        image_rgb,
        rooms=rooms,
        use_ocr=use_ocr,
        custom_detector=custom_detector,
        extra_candidates=extra_candidates,
    )
    mask = build_inpaint_mask(
        image_rgb,
        pins,
        use_sam2=use_sam2,
        dilate_px=dilate_px,
        extra_erase_rects=extra_erase_rects,
    )
    player_rgb, method = inpaint_map(image_rgb, mask, use_lama=use_lama)
    return player_rgb, pins, mask, method
