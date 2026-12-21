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
    locked: bool = False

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
            locked=bool(data.get("locked", False)),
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


@dataclass
class VectorGeometry:
    """Native PDF vector linework extracted via PyMuPDF page.get_drawings()."""

    page_index: int
    wall_segments: list[WallSegment] = field(default_factory=list)
    door_segments: list[tuple[float, float, float, float]] = field(default_factory=list)
    grid_lines_x: list[float] = field(default_factory=list)
    grid_lines_y: list[float] = field(default_factory=list)
    raw_drawing_count: int = 0

    @property
    def has_vector_walls(self) -> bool:
        return len(self.wall_segments) >= 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "wall_segments": [w.to_dict() for w in self.wall_segments],
            "door_segments": [list(seg) for seg in self.door_segments],
            "grid_lines_x": list(self.grid_lines_x),
            "grid_lines_y": list(self.grid_lines_y),
            "raw_drawing_count": self.raw_drawing_count,
        }


@dataclass
class RoomLight:
    """A spatially placed light source extracted from room prose."""

    light_id: str
    room_id: str
    x: float
    y: float
    bright: float = 20.0
    dim: float = 40.0
    color: str = "#ffad5c"
    animation_type: str = "torch"
    source_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomLight:
        return cls(
            light_id=str(data["light_id"]),
            room_id=str(data.get("room_id", "")),
            x=float(data["x"]),
            y=float(data["y"]),
            bright=float(data.get("bright", 20.0)),
            dim=float(data.get("dim", 40.0)),
            color=str(data.get("color", "#ffad5c")),
            animation_type=str(data.get("animation_type", "torch")),
            source_text=str(data.get("source_text", "")),
        )


@dataclass
class RoomTrap:
    """A spatially placed trap hazard extracted from room prose."""

    trap_id: str
    room_id: str
    x: float
    y: float
    name: str
    dc: int | None = None
    damage: str = ""
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomTrap:
        raw_dc = data.get("dc")
        return cls(
            trap_id=str(data["trap_id"]),
            room_id=str(data.get("room_id", "")),
            x=float(data["x"]),
            y=float(data["y"]),
            name=str(data.get("name", "Trap")),
            dc=int(raw_dc) if raw_dc is not None else None,
            damage=str(data.get("damage", "")),
            description=str(data.get("description", "")),
        )


@dataclass
class RoomPolygon:
    """A closed planar room polygon linked to map pins, portals, and prose features."""

    polygon_id: str
    vertices: list[tuple[float, float]]
    area_px: float
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    room_id: str = ""
    pin_ids: list[str] = field(default_factory=list)
    portal_ids: list[str] = field(default_factory=list)
    adjacent_room_ids: list[str] = field(default_factory=list)
    locked: bool = False
    lock_dc: int | None = None
    lights: list[RoomLight] = field(default_factory=list)
    traps: list[RoomTrap] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "polygon_id": self.polygon_id,
            "vertices": [[round(x, 2), round(y, 2)] for x, y in self.vertices],
            "area_px": round(self.area_px, 2),
            "centroid": [round(self.centroid[0], 2), round(self.centroid[1], 2)],
            "bbox": [round(v, 2) for v in self.bbox],
            "room_id": self.room_id,
            "pin_ids": list(self.pin_ids),
            "portal_ids": list(self.portal_ids),
            "adjacent_room_ids": list(self.adjacent_room_ids),
            "locked": self.locked,
            "lock_dc": self.lock_dc,
            "lights": [lt.to_dict() for lt in self.lights],
            "traps": [tr.to_dict() for tr in self.traps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomPolygon:
        raw_verts = data.get("vertices", [])
        verts = [(float(pt[0]), float(pt[1])) for pt in raw_verts]
        raw_c = data.get("centroid", [0.0, 0.0])
        raw_b = data.get("bbox", [0.0, 0.0, 0.0, 0.0])
        raw_dc = data.get("lock_dc")
        return cls(
            polygon_id=str(data["polygon_id"]),
            vertices=verts,
            area_px=float(data.get("area_px", 0.0)),
            centroid=(float(raw_c[0]), float(raw_c[1])),
            bbox=(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3])),
            room_id=str(data.get("room_id", "")),
            pin_ids=[str(v) for v in data.get("pin_ids", [])],
            portal_ids=[str(v) for v in data.get("portal_ids", [])],
            adjacent_room_ids=[str(v) for v in data.get("adjacent_room_ids", [])],
            locked=bool(data.get("locked", False)),
            lock_dc=int(raw_dc) if raw_dc is not None else None,
            lights=[RoomLight.from_dict(lt) for lt in data.get("lights", [])],
            traps=[RoomTrap.from_dict(tr) for tr in data.get("traps", [])],
        )
