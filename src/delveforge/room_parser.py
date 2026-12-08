"""Layout-aware RPG room key extraction via PP-DocLayoutV4 / PaddleOCR-VL-1.8 and PyMuPDF."""

from __future__ import annotations

import gc
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
from PIL import Image

from .models import AdventureData, BlockKind, DelveForgeError, DocBlock, RoomEntry
from .pdf_ingest import open_pdf, page_text_coverage, render_page

_ROOM_HEADING_RE = re.compile(
    r"^(?:#+\s*)?"
    r"(?:(?P<prefix>Area|Room|Chamber|Location|Encounter)\s+(?P<pref_id>\d+[A-Za-z]?|[ST]\d*|[A-Z]\d?)|"
    r"(?P<bare_id>(?:\d+[A-Za-z]?|[ST]\d*))(?=\s*[\.\):\-–—]))"
    r"(?:\s*[\.\):\-–—]+\s*|\s+)"
    r"(?P<title>[A-Za-z0-9][^\n]{1,100})$",
    re.IGNORECASE,
)

_ROOM_NUMBER_ONLY_RE = re.compile(
    r"^(?:#+\s*)?(?:Area|Room|Chamber|Location)\s+(?P<id>\d+[A-Za-z]?|[ST]\d*|[A-Z]\d?)\s*$",
    re.IGNORECASE,
)

_STATBLOCK_LINE_RE = re.compile(
    r"(?:\bAC\s*\d+|\bHP\s*\d+|\bHit Points\b|\bArmor Class\b|\bChallenge\b|\bCR\s+\d|"
    r"\bSTR\b.*\bDEX\b.*\bCON\b|\bSpeed\s+\d+\s*ft|\bSaving Throws\b|\bDamage Immunities\b)",
    re.IGNORECASE,
)

_INLINE_HEADING_RE = re.compile(
    r"^(?P<head>(?:(?:Area|Room|Chamber|Location|Encounter)\s+(?:\d+[A-Za-z]?|[ST]\d*|[A-Z]\d?)|"
    r"(?:\d+[A-Za-z]?|[ST]\d*))\s*[\.\):\-–—]+\s+[A-Z][^.!?]{1,42})\.\s+(?P<rest>[A-Z].{8,})$"
)


def _split_inline_heading(line: str, bold_split_pos: int | None = None) -> tuple[str, str] | None:
    """Split a combined '1. Entry Hall. Prose...' line into (heading, body_rest) if valid."""
    if bold_split_pos and 3 <= bold_split_pos < len(line) - 4:
        head = line[:bold_split_pos].strip()
        rest = line[bold_split_pos:].strip()
        if head and rest and parse_room_heading(head) is not None:
            return head, rest
    m = _INLINE_HEADING_RE.match(line.strip())
    if m:
        head = m.group("head").strip()
        rest = m.group("rest").strip()
        if parse_room_heading(head) is not None and len(head.split()) <= 6:
            return head, rest
    return None


def parse_room_heading(line: str) -> tuple[str, str] | None:
    """Return (canonical_room_id, title) if line is a room key heading, else None."""
    cleaned = re.sub(r"\s+", " ", line.strip())
    if not cleaned or len(cleaned) > 120:
        return None
    # Reject sentences that merely start with a list item inside body prose (e.g. "1. The door opens to...")
    m = _ROOM_HEADING_RE.match(cleaned)
    if m:
        room_id = (m.group("pref_id") or m.group("bare_id") or "").upper()
        title = m.group("title").strip(" .:-–—")
        word_count = len(title.split())
        has_prefix = bool(m.group("prefix"))
        # Single-letter bare IDs like "S." / "T." require uppercase title start so prose doesn't false-match
        if not has_prefix and room_id in {"S", "T"} and not title[:1].isupper():
            return None
        # Bare numeric headings should look like a title (<= 9 words, not ending with sentence punctuation unless short)
        if not has_prefix:
            if word_count > 9 or (cleaned.endswith((".", "!", "?")) and word_count > 5):
                return None
            # Reject pure stat/dice lines like "1. 2d6 damage"
            if re.match(r"^\d+d\d+", title, re.IGNORECASE):
                return None
        return room_id, title
    m_only = _ROOM_NUMBER_ONLY_RE.match(cleaned)
    if m_only:
        rid = m_only.group("id").upper()
        return rid, f"Area {rid}"
    return None


_READ_ALOUD_PREFIX_RE = re.compile(r"^(?:Read\s+Aloud|Boxed\s+Text)\s*:\s*", re.IGNORECASE)


def _looks_like_statblock(text: str, source_label: str = "") -> bool:
    """Return True if a block represents a stat block or Markdown/HTML table."""
    if source_label.lower() in {"table", "formula"}:
        return True
    stripped = text.strip()
    if stripped.startswith("<table") or (stripped.startswith("|") and "\n|" in stripped):
        return True
    hits = len(_STATBLOCK_LINE_RE.findall(stripped))
    return hits >= 2 or (hits >= 1 and len(stripped) < 420 and "\n" in stripped)


def _sort_blocks_reading_order(
    raw_blocks: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    """Sort blocks in multi-column reading order when a page has a clear vertical gutter."""
    if len(raw_blocks) <= 1 or page_width <= 0:
        return sorted(raw_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    mid = page_width * 0.5
    left_col: list[dict[str, Any]] = []
    right_col: list[dict[str, Any]] = []
    full_span: list[dict[str, Any]] = []

    for b in raw_blocks:
        x0, _, x1, _ = b["bbox"]
        w = x1 - x0
        if w > page_width * 0.58 or (x0 < mid * 0.85 and x1 > mid * 1.15):
            full_span.append(b)
        elif (x0 + x1) * 0.5 < mid:
            left_col.append(b)
        else:
            right_col.append(b)

    # Detect two-column prose when both left and right columns carry blocks
    if len(left_col) >= 1 and len(right_col) >= 1:
        full_span.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        left_col.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right_col.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        top_y = min(b["bbox"][1] for b in left_col + right_col)
        headers = [b for b in full_span if b["bbox"][3] <= top_y + 12.0]
        trailers = [b for b in full_span if b["bbox"][3] > top_y + 12.0]
        return headers + left_col + right_col + trailers

    return sorted(raw_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


def _extract_callout_rects(page: fitz.Page) -> list[fitz.Rect]:
    """Collect filled/bordered drawing rectangles that commonly wrap read-aloud boxes."""
    rects: list[fitz.Rect] = []
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        area = float(r.width * r.height)
        if area < 1200.0 or area > page_area * 0.65:
            continue
        if r.width < 80.0 or r.height < 20.0:
            continue
        fill = d.get("fill")
        stroke = d.get("color")
        if fill is not None or stroke is not None:
            rects.append(fitz.Rect(r))
    return rects


def _extract_blocks_pymupdf(page: fitz.Page, page_index: int) -> list[dict[str, Any]]:
    """Extract multi-column ordered raw blocks from a selectable-text PDF page."""
    callout_rects = _extract_callout_rects(page)
    raw_items: list[dict[str, Any]] = []

    # Extract tables first so we can keep statblocks cleanly formatted as Markdown tables
    table_rects: list[fitz.Rect] = []
    try:
        tables = page.find_tables()
        for tbl in tables.tables:
            t_rect = fitz.Rect(tbl.bbox)
            rows = tbl.extract() or []
            clean_rows = [
                [re.sub(r"\s+", " ", str(cell or "").strip()) for cell in row] for row in rows
            ]
            clean_rows = [r for r in clean_rows if any(r)]
            if not clean_rows:
                continue
            header = "| " + " | ".join(clean_rows[0]) + " |"
            sep = "| " + " | ".join(["---"] * len(clean_rows[0])) + " |"
            body_rows = ["| " + " | ".join(r) + " |" for r in clean_rows[1:]]
            md = "\n".join([header, sep, *body_rows])
            table_rects.append(t_rect)
            raw_items.append(
                {
                    "page_index": page_index,
                    "bbox": tuple(float(v) for v in tbl.bbox),
                    "text": md,
                    "source_label": "table",
                    "is_italic": False,
                    "in_callout": False,
                }
            )
    except Exception:
        pass

    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = tuple(float(v) for v in block.get("bbox", (0.0, 0.0, 0.0, 0.0)))
        b_rect = fitz.Rect(*bbox)
        if any((b_rect & tr).get_area() > 0.65 * max(1.0, b_rect.get_area()) for tr in table_rects):
            continue

        lines_out: list[tuple[str, int | None]] = []
        total_chars = 0
        italic_chars = 0
        bold_chars = 0
        max_font = 0.0
        for line in block.get("lines", []):
            span_texts: list[str] = []
            first_bold_end: int | None = None
            seen_bold_start = False
            saw_nonbold_after = False
            char_cursor = 0
            for span in line.get("spans", []):
                stext = str(span.get("text", ""))
                if not stext:
                    continue
                span_texts.append(stext)
                n_chars = len(stext.strip())
                total_chars += n_chars
                flags = int(span.get("flags", 0))
                font_name = str(span.get("font", "")).lower()
                is_span_italic = bool((flags & 2) or "italic" in font_name or "oblique" in font_name)
                is_span_bold = bool((flags & 16) or "bold" in font_name or "black" in font_name)
                if is_span_italic:
                    italic_chars += n_chars
                if is_span_bold:
                    bold_chars += n_chars
                    if not saw_nonbold_after and n_chars > 0:
                        seen_bold_start = True
                        first_bold_end = char_cursor + len(stext)
                elif seen_bold_start and n_chars > 0:
                    saw_nonbold_after = True
                char_cursor += len(stext)
                max_font = max(max_font, float(span.get("size", 0.0)))
            joined_raw = "".join(span_texts)
            lead_ws = len(joined_raw) - len(joined_raw.lstrip())
            joined = joined_raw.strip()
            if joined:
                rel_split = (first_bold_end - lead_ws) if (saw_nonbold_after and first_bold_end is not None) else None
                lines_out.append((joined, rel_split))

        if not lines_out:
            continue

        in_callout = any(
            (b_rect & cr).get_area() >= 0.60 * max(1.0, b_rect.get_area()) for cr in callout_rects
        )
        is_italic = total_chars > 0 and (italic_chars / total_chars) >= 0.65
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65

        # Split inside a block whenever a line matches a full or inline bold/period room heading
        current_buf: list[str] = []
        for ln, split_pos in lines_out:
            inline = _split_inline_heading(ln, bold_split_pos=split_pos)
            is_full_heading = parse_room_heading(ln) is not None
            if is_full_heading or inline is not None:
                if current_buf:
                    raw_items.append(
                        {
                            "page_index": page_index,
                            "bbox": bbox,
                            "text": "\n".join(current_buf),
                            "source_label": "text",
                            "is_italic": is_italic,
                            "is_bold": is_bold,
                            "in_callout": in_callout,
                        }
                    )
                    current_buf = []
                head_txt = inline[0] if inline is not None else ln
                raw_items.append(
                    {
                        "page_index": page_index,
                        "bbox": bbox,
                        "text": head_txt,
                        "source_label": "paragraph_title",
                        "is_italic": False,
                        "is_bold": True,
                        "in_callout": False,
                    }
                )
                if inline is not None and inline[1]:
                    current_buf.append(inline[1])
            else:
                current_buf.append(ln)
        if current_buf:
            raw_items.append(
                {
                    "page_index": page_index,
                    "bbox": bbox,
                    "text": "\n".join(current_buf),
                    "source_label": "paragraph_title" if (is_bold and len(current_buf) == 1 and max_font >= 11.0) else "text",
                    "is_italic": is_italic,
                    "is_bold": is_bold,
                    "in_callout": in_callout,
                }
            )

    return _sort_blocks_reading_order(raw_items, float(page.rect.width))


def _blocks_from_paddle_result(res_obj: Any, page_index: int) -> list[dict[str, Any]]:
    """Convert a PaddleOCR-VL v1.8 prediction result into normalized raw block dicts."""
    payload = res_obj.json if hasattr(res_obj, "json") else res_obj
    if isinstance(payload, dict) and "res" in payload:
        payload = payload["res"]
    parsing_list = payload.get("parsing_res_list", []) if isinstance(payload, dict) else []

    items: list[dict[str, Any]] = []
    sorted_list = sorted(
        parsing_list,
        key=lambda b: (
            int(b.get("block_order")) if b.get("block_order") is not None else 10**6,
            b.get("block_bbox", [0, 0, 0, 0])[1],
            b.get("block_bbox", [0, 0, 0, 0])[0],
        ),
    )
    for b in sorted_list:
        label = str(b.get("block_label", "text"))
        if label in {"header", "footer", "header_image", "footer_image", "number", "image"}:
            continue
        content = str(b.get("block_content", "")).strip()
        if not content:
            continue
        bbox = tuple(float(v) for v in b.get("block_bbox", (0.0, 0.0, 0.0, 0.0)))
        quad = [[float(pt[0]), float(pt[1])] for pt in b.get("block_quad", [])]

        # Split blocks where PaddleOCR-VL merged a heading and its body paragraph
        for chunk in [c.strip() for c in re.split(r"\n{2,}", content) if c.strip()]:
            lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
            inline = _split_inline_heading(lines[0]) if lines else None
            if inline is not None:
                items.append(
                    {
                        "page_index": page_index,
                        "bbox": bbox,
                        "quad": quad,
                        "text": inline[0],
                        "source_label": "paragraph_title",
                        "is_italic": False,
                        "in_callout": False,
                    }
                )
                rest = "\n".join([inline[1], *lines[1:]]).strip()
                if rest:
                    items.append(
                        {
                            "page_index": page_index,
                            "bbox": bbox,
                            "quad": quad,
                            "text": rest,
                            "source_label": label,
                            "is_italic": False,
                            "in_callout": label in {"aside_text", "quote"},
                        }
                    )
            elif lines and parse_room_heading(lines[0]) is not None and len(lines) > 1:
                items.append(
                    {
                        "page_index": page_index,
                        "bbox": bbox,
                        "quad": quad,
                        "text": lines[0],
                        "source_label": "paragraph_title",
                        "is_italic": False,
                        "in_callout": False,
                    }
                )
                rest = "\n".join(lines[1:])
                items.append(
                    {
                        "page_index": page_index,
                        "bbox": bbox,
                        "quad": quad,
                        "text": rest,
                        "source_label": label,
                        "is_italic": False,
                        "in_callout": label in {"aside_text", "quote"},
                    }
                )
            else:
                items.append(
                    {
                        "page_index": page_index,
                        "bbox": bbox,
                        "quad": quad,
                        "text": chunk,
                        "source_label": label,
                        "is_italic": False,
                        "in_callout": label in {"aside_text", "quote"},
                    }
                )
    return items


class PaddleVLPipelineRunner:
    """Lazy wrapper around PaddleOCRVL(pipeline_version='v1.8') with clean GPU unload."""

    def __init__(self, use_layout_deform: bool = False) -> None:
        self.use_layout_deform = use_layout_deform
        self._pipe: Any = None

    def _ensure_loaded(self) -> Any:
        if self._pipe is None:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            try:
                from paddleocr import PaddleOCRVL

                self._pipe = PaddleOCRVL(
                    pipeline_version="v1.8",
                    use_layout_deform=self.use_layout_deform,
                )
            except Exception as exc:
                raise DelveForgeError(
                    f"Failed to initialize PaddleOCR-VL v1.8 ({exc}). "
                    "Ensure PaddleOCR weights are cached or run with --no-ai / --ocr-mode pymupdf for selectable PDFs."
                ) from exc
        return self._pipe

    def predict_page(self, image_rgb: Any, page_index: int) -> list[dict[str, Any]]:
        pipe = self._ensure_loaded()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            Image.fromarray(image_rgb).save(tmp_path)
            results = pipe.predict(tmp_path, use_layout_deform=self.use_layout_deform)
            if not results:
                return []
            return _blocks_from_paddle_result(results[0], page_index)
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass

    def close(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            gc.collect()
            try:
                import paddle

                if paddle.device.is_compiled_with_cuda():
                    paddle.device.cuda.empty_cache()
            except Exception:
                pass


def _classify_block(raw: dict[str, Any], after_heading: bool) -> BlockKind:
    """Classify a normalized raw block into one of the four semantic room_parser categories."""
    text = raw["text"].strip()
    label = str(raw.get("source_label", "text"))

    if parse_room_heading(text) is not None:
        return "room_heading"
    if _looks_like_statblock(text, label):
        return "statblock_table"
    if (
        raw.get("in_callout")
        or _READ_ALOUD_PREFIX_RE.match(text)
        or text.startswith(">")
        or (after_heading and raw.get("is_italic") and len(text) >= 15)
    ):
        return "read_aloud"
    return "body"


def _clean_read_aloud(text: str) -> str:
    cleaned = _READ_ALOUD_PREFIX_RE.sub("", text.strip())
    if cleaned.startswith(">"):
        cleaned = "\n".join(ln.lstrip("> ").rstrip() for ln in cleaned.splitlines())
    return cleaned.strip()


def parse_rooms(
    pdf_path: str | Path,
    *,
    map_pages: set[int] | None = None,
    ocr_mode: str = "auto",
    use_layout_deform: bool = False,
    dpi: int = 180,
    ocr_runner: Callable[[Any, int], list[dict[str, Any]]] | None = None,
) -> AdventureData:
    """Extract reading-order blocks and group room entries from an adventure PDF.

    ocr_mode:
      - 'auto': PyMuPDF for pages with selectable text, PaddleOCRVL v1.8 for scanned pages.
      - 'paddle': Force PaddleOCRVL(pipeline_version='v1.8') on every prose page.
      - 'pymupdf': Pure PyMuPDF extraction without neural OCR weights.
    """
    if ocr_mode not in {"auto", "paddle", "pymupdf"}:
        raise DelveForgeError(f"Unsupported ocr_mode '{ocr_mode}'. Expected auto, paddle, or pymupdf.")

    doc = open_pdf(pdf_path)
    title = Path(pdf_path).stem.replace("_", " ").replace("-", " ").strip().title() or "Adventure"
    skip_pages = map_pages or set()
    vl_runner: PaddleVLPipelineRunner | None = None
    used_engine = "pymupdf"

    raw_blocks_all: list[DocBlock] = []
    overview_blocks: list[DocBlock] = []
    rooms: list[RoomEntry] = []
    active_room: RoomEntry | None = None
    just_saw_heading = False
    global_order = 0

    meta_title = str((doc.metadata or {}).get("title") or "").strip()
    bad_meta = ("untitled", "document", "microsoft word", "homebrewery", "gm binder", "indesign")
    if (
        meta_title
        and 3 <= len(meta_title) <= 80
        and not any(tok in meta_title.lower() for tok in bad_meta)
        and not meta_title.lower().endswith((".pdf", ".docx", ".doc"))
    ):
        title = meta_title

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            cov = page_text_coverage(page)
            has_text = cov > 0.015

            # Skip full-page pure map pages unless they carry substantial prose (>18% coverage)
            if page_index in skip_pages and cov < 0.18:
                continue

            if ocr_runner is not None:
                used_engine = "custom"
                rendered = render_page(doc, page_index, dpi=dpi)
                page_raw = ocr_runner(rendered, page_index)
            elif ocr_mode == "paddle" or (ocr_mode == "auto" and not has_text):
                used_engine = "paddleocr-vl-1.8"
                if vl_runner is None:
                    vl_runner = PaddleVLPipelineRunner(use_layout_deform=use_layout_deform)
                rendered = render_page(doc, page_index, dpi=dpi)
                page_raw = vl_runner.predict_page(rendered, page_index)
            else:
                page_raw = _extract_blocks_pymupdf(page, page_index)

            for raw in page_raw:
                text = raw["text"].strip()
                if not text:
                    continue
                kind = _classify_block(raw, after_heading=just_saw_heading)
                global_order += 1
                doc_block = DocBlock(
                    page_index=page_index,
                    kind=kind,
                    text=text,
                    bbox=tuple(float(v) for v in raw.get("bbox", (0.0, 0.0, 0.0, 0.0))),
                    order=global_order,
                    quad=raw.get("quad", []),
                    html=text if text.startswith("<table") else "",
                    source_label=str(raw.get("source_label", "")),
                )
                raw_blocks_all.append(doc_block)

                if kind == "room_heading":
                    parsed = parse_room_heading(text)
                    assert parsed is not None
                    room_id, room_title = parsed
                    entry_id = f"dfj{len(rooms) + 1:013d}"
                    active_room = RoomEntry(
                        room_id=room_id,
                        heading=text,
                        title=room_title,
                        pages=[page_index],
                        entry_id=entry_id,
                    )
                    rooms.append(active_room)
                    just_saw_heading = True
                    continue

                just_saw_heading = False
                if active_room is None:
                    overview_blocks.append(doc_block)
                else:
                    if page_index not in active_room.pages:
                        active_room.pages.append(page_index)
                    if kind == "read_aloud":
                        active_room.read_aloud.append(_clean_read_aloud(text))
                    elif kind == "statblock_table":
                        active_room.statblocks.append(text)
                    else:
                        active_room.body.append(text)
    finally:
        doc.close()
        if vl_runner is not None:
            vl_runner.close()

    # Check PDF metadata title or first title block if clean
    for idx, blk in enumerate(overview_blocks[:2]):
        if blk.source_label in {"doc_title", "title"} or (idx == 0 and blk.source_label == "paragraph_title"):
            if 3 <= len(blk.text) <= 80:
                title = blk.text.strip()
                break

    return AdventureData(
        title=title,
        overview=overview_blocks,
        rooms=rooms,
        raw_blocks=raw_blocks_all,
        map_pages=sorted(skip_pages),
        ocr_engine=used_engine,
    )
