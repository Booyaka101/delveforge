"""Shared domain dataclasses and user-facing error type for DelveForge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


class DelveForgeError(Exception):
    """Actionable domain error raised for invalid inputs or blocked states."""


BlockKind = Literal["room_heading", "read_aloud", "statblock_table", "body"]
PinKind = Literal["room", "secret", "trap"]
GridKind = Literal["square", "hex", "none"]


@dataclass
class MapCandidate:
    """A scored map image candidate extracted from a PDF page."""

    candidate_id: str
    page_index: int
    source_kind: Literal["embedded", "rendered_page"]
    width: int
    height: int
    score: float
    bbox_pdf: tuple[float, float, float, float]
    image_path: str = ""
    reasons: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox_pdf"] = list(self.bbox_pdf)
        return data


@dataclass
class DocBlock:
    """A single layout-ordered content block extracted from an adventure page."""

    page_index: int
    kind: BlockKind
    text: str
    bbox: tuple[float, float, float, float]
    order: int
    quad: list[list[float]] = field(default_factory=list)
    html: str = ""
    source_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocBlock:
        raw_bbox = data.get("bbox", [0.0, 0.0, 0.0, 0.0])
        bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        return cls(
            page_index=int(data.get("page_index", 0)),
            kind=data.get("kind", "body"),
            text=str(data.get("text", "")),
            bbox=bbox,
            order=int(data.get("order", 0)),
            quad=[[float(pt[0]), float(pt[1])] for pt in data.get("quad", [])],
            html=str(data.get("html", "")),
            source_label=str(data.get("source_label", "")),
        )


@dataclass
class RoomEntry:
    """Structured room key entry grouped from reading-order adventure blocks."""

    room_id: str
    heading: str
    title: str
    read_aloud: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)
    statblocks: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    entry_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomEntry:
        return cls(
            room_id=str(data["room_id"]),
            heading=str(data.get("heading", data["room_id"])),
            title=str(data.get("title", "")),
            read_aloud=[str(v) for v in data.get("read_aloud", [])],
            body=[str(v) for v in data.get("body", [])],
            statblocks=[str(v) for v in data.get("statblocks", [])],
            pages=[int(p) for p in data.get("pages", [])],
            entry_id=str(data.get("entry_id", "")),
        )


@dataclass
class MapPin:
    """A map label location linked to a room entry or secret/trap marker."""

    pin_id: str
    label: str
    room_id: str
    kind: PinKind
    x: float
    y: float
    bbox: tuple[int, int, int, int]
    confidence: float = 1.0
    title: str = ""
    entry_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapPin:
        px = float(data["x"])
        py = float(data["y"])
        raw_bbox = data.get("bbox", [int(px) - 10, int(py) - 10, int(px) + 10, int(py) + 10])
        bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
        return cls(
            pin_id=str(data["pin_id"]),
            label=str(data["label"]),
            room_id=str(data.get("room_id", data["label"])),
            kind=data.get("kind", "room"),
            x=px,
            y=py,
            bbox=bbox,
            confidence=float(data.get("confidence", 1.0)),
            title=str(data.get("title", "")),
            entry_id=str(data.get("entry_id", "")),
        )


@dataclass
class WallSegment:
    """A single wall segment in pixel coordinates with Foundry/UVTT flags."""

    wall_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    door: int = 0  # 0=wall, 1=door, 2=secret
    ds: int = 0    # 0=closed, 1=open, 2=locked

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WallSegment:
        return cls(
            wall_id=str(data["wall_id"]),
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            door=int(data.get("door", 0)),
            ds=int(data.get("ds", 0)),
        )


@dataclass
class Portal:
    """A doorway or secret portal opening between walls."""

    portal_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    closed: bool = True
    freestanding: bool = False
    secret: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Portal:
        return cls(
            portal_id=str(data["portal_id"]),
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            closed=bool(data.get("closed", True)),
            freestanding=bool(data.get("freestanding", False)),
            secret=bool(data.get("secret", False)),
        )


@dataclass
class GridInfo:
    """Detected or user-overridden battlemap grid geometry."""

    grid_type: GridKind = "square"
    pixels_per_grid: int = 64
    offset_x: float = 0.0
    offset_y: float = 0.0
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridInfo:
        return cls(
            grid_type=data.get("grid_type", "square"),
            pixels_per_grid=int(data.get("pixels_per_grid", 64)),
            offset_x=float(data.get("offset_x", 0.0)),
            offset_y=float(data.get("offset_y", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class AdventureData:
    """Complete parsed adventure structure produced by room_parser."""

    title: str
    overview: list[DocBlock] = field(default_factory=list)
    rooms: list[RoomEntry] = field(default_factory=list)
    raw_blocks: list[DocBlock] = field(default_factory=list)
    map_pages: list[int] = field(default_factory=list)
    ocr_engine: str = "pymupdf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "overview": [b.to_dict() for b in self.overview],
            "rooms": [r.to_dict() for r in self.rooms],
            "raw_blocks": [b.to_dict() for b in self.raw_blocks],
            "map_pages": list(self.map_pages),
            "ocr_engine": self.ocr_engine,
        }
