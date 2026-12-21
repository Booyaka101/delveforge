"""Opt-in Foundry VTT v14 live push client with injectable HTTP transport."""

from __future__ import annotations

import base64
import http.client
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from .exporters import _png_bytes, build_foundry_data
from .models import DelveForgeError, GridInfo, MapPin, Portal, RoomEntry, RoomPolygon, WallSegment

# Injectable transport signature: (method, url, headers, body_bytes, timeout_s) -> (status_code, response_bytes)
TransportFn = Callable[[str, str, dict[str, str], bytes, float], tuple[int, bytes]]


@dataclass
class FoundryPushConfig:
    """Configuration for opt-in Foundry VTT v14 live REST/relay push."""

    base_url: str
    api_key: str = ""
    world_id: str = ""
    timeout_s: float = 15.0
    verify_status: bool = True
    dry_run: bool = False


@dataclass
class FoundryPushResult:
    """Structured summary returned after pushing or dry-running a Foundry v14 bundle."""

    ok: bool
    dry_run: bool
    base_url: str
    module_id: str
    scene_id: str
    journals_pushed: int
    walls_pushed: int
    lights_pushed: int
    regions_pushed: int
    foundry_version: str = ""
    responses: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise DelveForgeError(
            f"Invalid Foundry base URL '{base_url}'. URL must not contain whitespace or control characters."
        )
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DelveForgeError(
            f"Invalid Foundry base URL '{base_url}'. Expected an http:// or https:// URL."
        )
    return cleaned


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(
        url,
        data=body if method.upper() != "GET" else None,
        headers=headers,
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if hasattr(exc, "read") else b""
        return int(exc.code), err_body
    except TimeoutError as exc:
        raise DelveForgeError(f"Foundry endpoint '{url}' timed out after {timeout_s:g}s.") from exc
    except urllib.error.URLError as exc:
        raise DelveForgeError(f"Failed to reach Foundry endpoint '{url}': {exc.reason}") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise DelveForgeError(f"Foundry endpoint '{url}' connection error: {exc}") from exc


def _send_json_request(
    transport: TransportFn,
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    status, raw = transport(method, url, headers, body, timeout_s)
    text = raw.decode("utf-8", errors="replace").strip()
    if not (200 <= status < 300):
        raise DelveForgeError(
            f"Foundry v14 live push failed ({method} {url} -> HTTP {status}): {text[:240] or 'empty body'}"
        )
    if not text:
        return {"status": status}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DelveForgeError(
            f"Foundry endpoint returned invalid JSON ({method} {url}): {text[:160]}"
        ) from exc
    return parsed if isinstance(parsed, dict) else {"data": parsed}


def push_to_foundry_v14(
    config: FoundryPushConfig,
    title: str,
    player_rgb: np.ndarray,
    rooms: list[RoomEntry],
    pins: list[MapPin],
    walls: list[WallSegment],
    portals: list[Portal],
    grid_info: GridInfo,
    *,
    room_polygons: list[RoomPolygon] | None = None,
    transport: TransportFn | None = None,
) -> FoundryPushResult:
    """Push journals and a v14 scene (walls, doors, lights, regions) to a live Foundry v14 endpoint."""
    base_url = _validate_base_url(config.base_url)
    if not math.isfinite(config.timeout_s) or config.timeout_s <= 0:
        raise DelveForgeError("Foundry push timeout_s must be a finite positive number.")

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
    scene = scenes[0]
    mod_id = manifest["id"]
    scene_id = str(scene["_id"])

    if config.dry_run:
        return FoundryPushResult(
            ok=True,
            dry_run=True,
            base_url=base_url,
            module_id=mod_id,
            scene_id=scene_id,
            journals_pushed=len(journals),
            walls_pushed=len(scene.get("walls", [])),
            lights_pushed=len(scene.get("lights", [])),
            regions_pushed=len(scene.get("regions", [])),
            responses={"manifest": manifest, "scene_name": scene["name"]},
        )

    tx = transport if transport is not None else _urllib_transport
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-DelveForge-Target": "foundry-v14",
    }
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
        headers["X-API-Key"] = config.api_key
    if config.world_id:
        headers["X-Foundry-World"] = config.world_id

    responses: dict[str, Any] = {}
    foundry_version = ""
    if config.verify_status:
        status_resp = _send_json_request(
            tx, "GET", f"{base_url}/api/status", headers, None, config.timeout_s
        )
        responses["status"] = status_resp
        foundry_version = str(status_resp.get("version", status_resp.get("generation", "")))

    journals_payload = {
        "worldId": config.world_id or None,
        "moduleId": mod_id,
        "keepId": True,
        "documents": journals,
    }
    responses["journals"] = _send_json_request(
        tx, "POST", f"{base_url}/api/v14/journals", headers, journals_payload, config.timeout_s
    )

    scene_payload = {
        "worldId": config.world_id or None,
        "moduleId": mod_id,
        "keepId": True,
        "document": scene,
        "assets": {
            "player_map.png": base64.b64encode(_png_bytes(player_rgb)).decode("ascii"),
        },
    }
    responses["scene"] = _send_json_request(
        tx, "POST", f"{base_url}/api/v14/scenes", headers, scene_payload, config.timeout_s
    )

    return FoundryPushResult(
        ok=True,
        dry_run=False,
        base_url=base_url,
        module_id=mod_id,
        scene_id=scene_id,
        journals_pushed=len(journals),
        walls_pushed=len(scene.get("walls", [])),
        lights_pushed=len(scene.get("lights", [])),
        regions_pushed=len(scene.get("regions", [])),
        foundry_version=foundry_version,
        responses=responses,
    )
