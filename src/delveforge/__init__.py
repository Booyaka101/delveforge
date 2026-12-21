"""DelveForge: offline RPG adventure PDF to VTT and Obsidian workbench."""

__version__ = "1.0.0"

from .foundry_live import FoundryPushConfig, FoundryPushResult
from .models import (
    AdventureData,
    DelveForgeError,
    DocBlock,
    GridInfo,
    MapCandidate,
    MapPin,
    Portal,
    RoomEntry,
    RoomLight,
    RoomPolygon,
    RoomTrap,
    VectorGeometry,
    WallSegment,
)

__all__ = [
    "__version__",
    "AdventureData",
    "DelveForgeError",
    "DocBlock",
    "FoundryPushConfig",
    "FoundryPushResult",
    "GridInfo",
    "MapCandidate",
    "MapPin",
    "Portal",
    "RoomEntry",
    "RoomLight",
    "RoomPolygon",
    "RoomTrap",
    "VectorGeometry",
    "WallSegment",
]
