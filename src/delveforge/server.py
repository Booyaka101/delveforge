"""FastAPI local workbench server for interactive map scrubbing, wall editing, and export."""

from __future__ import annotations

import json
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Annotated, Any

import anyio
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from .foundry_live import FoundryPushConfig, TransportFn, push_to_foundry_v14
from .map_scrub import build_stroke_mask, inpaint_map
from .models import DelveForgeError, GridInfo, MapPin, Portal, RoomEntry, RoomPolygon, WallSegment
from .pipeline import export_from_state, run_build
from .topology import build_room_topology
from .wall_trace import trace_walls_and_portals

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class ProcessRequest(BaseModel):
    candidate_id: str | None = None
    wall_threshold: int = Field(default=95, ge=10, le=245)
    wall_min_thickness: int = Field(default=3, ge=1, le=20)
    hatch_suppression: bool = True
    grid_size: int | None = Field(default=None, ge=8, le=512)
    use_layout_deform: bool = False
    use_ai: bool | None = None
    use_map_ocr: bool = False
    dilate_px: int = Field(default=4, ge=0, le=24)


class RetraceRequest(BaseModel):
    wall_threshold: int = Field(default=95, ge=10, le=245)
    wall_min_thickness: int = Field(default=3, ge=1, le=20)
    hatch_suppression: bool = True
    grid_size: int | None = Field(default=None, ge=8, le=512)
    erase_rects: list[list[int]] = Field(default_factory=list)


class StateUpdateRequest(BaseModel):
    pins: list[dict[str, Any]] | None = None
    walls: list[dict[str, Any]] | None = None
    portals: list[dict[str, Any]] | None = None
    grid: dict[str, Any] | None = None
    erase_rects: list[list[int]] | None = None


class ScrubRequest(BaseModel):
    strokes: list[list[float]] = Field(default_factory=list)
    rects: list[list[int]] = Field(default_factory=list)
    use_ai: bool | None = None


class FoundryPushRequest(BaseModel):
    base_url: str
    api_key: str = ""
    world_id: str = ""
    timeout_s: float = Field(default=15.0, gt=0.0, le=120.0)
    verify_status: bool = True
    dry_run: bool = False


def create_app(
    work_dir: str | Path,
    *,
    initial_pdf: str | Path | None = None,
    use_ai: bool = True,
    foundry_transport: TransportFn | None = None,
) -> FastAPI:
    """Create a configured FastAPI application bound to a project output directory."""
    workspace = Path(work_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="DelveForge Workbench", version=__version__)
    work_lock = threading.Lock()

    runtime: dict[str, Any] = {
        "work_dir": workspace,
        "use_ai": use_ai,
        "state": None,
    }

    state_file = workspace / "project_state.json"
    if initial_pdf is not None:
        runtime["state"] = run_build(initial_pdf, workspace, use_ai=use_ai)
    elif state_file.exists():
        try:
            runtime["state"] = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            runtime["state"] = None

    def _require_state() -> dict[str, Any]:
        st = runtime.get("state")
        if not st:
            raise HTTPException(status_code=404, detail="No PDF project loaded yet. Upload a PDF first.")
        return st

    _download_urls = {
        "dd2vtt": "/api/download/dd2vtt",
        "foundry": "/api/download/foundry",
        "obsidian": "/api/download/obsidian",
        "player_map": "/api/download/player_map",
        "pins": "/api/download/pins",
    }

    def _with_urls(st: dict[str, Any]) -> dict[str, Any]:
        payload = dict(st)
        payload["dm_map_url"] = "/api/assets/dm_map.png"
        payload["player_map_url"] = "/api/assets/player_map.png"
        payload["downloads"] = dict(_download_urls)
        return payload

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Workbench UI static/index.html missing.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> JSONResponse:
        cuda_ok = False
        gpu_name = None
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        except Exception:
            pass
        return JSONResponse(
            {
                "status": "ok",
                "version": __version__,
                "cuda": cuda_ok,
                "gpu": gpu_name,
                "has_project": runtime["state"] is not None,
            }
        )

    @app.get("/api/state")
    def get_state() -> JSONResponse:
        st = runtime.get("state")
        if st is None:
            return JSONResponse({"has_project": False})
        return JSONResponse({"has_project": True, **_with_urls(st)})

    def _reset_workspace_artifacts() -> None:
        for stale_dir in ("candidates", "obsidian", ".scrub_undo"):
            target = workspace / stale_dir
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
        for stale_file in ("dm_map.png", "player_map.png", "map.dd2vtt", "foundry_module.zip", "obsidian_vault.zip"):
            (workspace / stale_file).unlink(missing_ok=True)

    @app.post("/api/upload")
    async def upload_pdf(file: Annotated[UploadFile, File(...)]) -> JSONResponse:
        filename = Path(file.filename or "adventure.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
        if filename == ".pdf":
            filename = "adventure.pdf"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        def _process_upload() -> dict[str, Any]:
            with work_lock:
                _reset_workspace_artifacts()
                pdf_dest = workspace / filename
                pdf_dest.write_bytes(data)
                st = run_build(pdf_dest, workspace, use_ai=bool(runtime["use_ai"]))
                runtime["state"] = st
                return st

        try:
            st = await anyio.to_thread.run_sync(_process_upload)
        except DelveForgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return JSONResponse({"has_project": True, **_with_urls(st)})

    @app.post("/api/process")
    def reprocess(req: ProcessRequest) -> JSONResponse:
        with work_lock:
            st = _require_state()
            pdf_path = st.get("pdf_path")
            if not pdf_path or not Path(pdf_path).exists():
                raise HTTPException(status_code=404, detail="Source PDF is missing from workspace.")
            erase_tuples = [
                (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
                for r in st.get("params", {}).get("erase_rects", [])
                if len(r) == 4
            ]
            effective_ai = bool(runtime["use_ai"]) if req.use_ai is None else req.use_ai
            undo_dir = workspace / ".scrub_undo"
            if undo_dir.exists():
                shutil.rmtree(undo_dir, ignore_errors=True)
            try:
                new_st = run_build(
                    pdf_path,
                    workspace,
                    candidate_id=req.candidate_id or st.get("selected_candidate"),
                    grid_size=req.grid_size,
                    wall_threshold=req.wall_threshold,
                    wall_min_thickness=req.wall_min_thickness,
                    hatch_suppression=req.hatch_suppression,
                    use_layout_deform=req.use_layout_deform,
                    use_ai=effective_ai,
                    use_map_ocr=req.use_map_ocr,
                    dilate_px=req.dilate_px,
                    erase_rects=erase_tuples or None,
                )
            except DelveForgeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            new_st["scrub_undo_depth"] = 0
            runtime["state"] = new_st
            return JSONResponse({"has_project": True, **_with_urls(new_st)})

    @app.post("/api/retrace")
    def retrace_walls(req: RetraceRequest) -> JSONResponse:
        with work_lock:
            st = _require_state()
            player_path = workspace / "player_map.png"
            if not player_path.exists():
                raise HTTPException(status_code=404, detail="player_map.png not found.")

            player_rgb = np.asarray(Image.open(player_path).convert("RGB"), dtype=np.uint8)
            pins = [MapPin.from_dict(p) for p in st.get("pins", [])]
            erase_tuples = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in req.erase_rects if len(r) == 4]
            walls, portals, grid_info, _ = trace_walls_and_portals(
                player_rgb,
                pins=pins,
                override_pixels_per_grid=req.grid_size,
                wall_threshold=req.wall_threshold,
                wall_min_thickness=req.wall_min_thickness,
                hatch_suppression=req.hatch_suppression,
                erase_rects=erase_tuples,
            )
            st["walls"] = [w.to_dict() for w in walls]
            st["portals"] = [p.to_dict() for p in portals]
            st["grid"] = grid_info.to_dict()
            rooms = [RoomEntry.from_dict(r) for r in st.get("rooms", [])]
            room_polygons = build_room_topology(
                walls,
                portals,
                rooms,
                pins,
                pixels_per_grid=grid_info.pixels_per_grid,
                map_size=(int(player_rgb.shape[1]), int(player_rgb.shape[0])),
            )
            st["room_polygons"] = [rp.to_dict() for rp in room_polygons]
            st["portals"] = [p.to_dict() for p in portals]
            st["wall_source"] = "raster"
            st["params"] = {
                **st.get("params", {}),
                "wall_threshold": req.wall_threshold,
                "wall_min_thickness": req.wall_min_thickness,
                "hatch_suppression": req.hatch_suppression,
                "pixels_per_grid": grid_info.pixels_per_grid,
                "erase_rects": req.erase_rects,
            }
            export_from_state(workspace, st)
            return JSONResponse({"has_project": True, **_with_urls(st)})

    @app.post("/api/scrub")
    def scrub_strokes(req: ScrubRequest) -> JSONResponse:
        with work_lock:
            st = _require_state()
            player_path = workspace / "player_map.png"
            if not player_path.exists():
                raise HTTPException(status_code=404, detail="player_map.png not found.")

            strokes = [(float(s[0]), float(s[1]), float(s[2])) for s in req.strokes if len(s) >= 3]
            rects = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in req.rects if len(r) == 4]
            if not strokes and not rects:
                raise HTTPException(status_code=400, detail="Provide at least one brush stroke or rectangle to scrub.")

            player_rgb = np.asarray(Image.open(player_path).convert("RGB"), dtype=np.uint8)
            mask = build_stroke_mask(player_rgb.shape[:2], strokes=strokes, rects=rects)
            if not np.any(mask > 0):
                raise HTTPException(status_code=400, detail="Scrub mask does not overlap the map image.")

            undo_dir = workspace / ".scrub_undo"
            undo_dir.mkdir(parents=True, exist_ok=True)
            existing_snaps = sorted(undo_dir.glob("snap_*.png"))
            next_idx = (int(existing_snaps[-1].stem.split("_")[1]) + 1) if existing_snaps else 1
            shutil.copy2(player_path, undo_dir / f"snap_{next_idx:04d}.png")
            for old_snap in existing_snaps[:-14]:
                old_snap.unlink(missing_ok=True)

            use_lama = bool(runtime["use_ai"]) if req.use_ai is None else req.use_ai
            scrubbed_rgb, method = inpaint_map(player_rgb, mask, use_lama=use_lama)
            Image.fromarray(scrubbed_rgb).save(player_path)
            st["inpaint_method"] = method
            st["scrub_undo_depth"] = len(list(undo_dir.glob("snap_*.png")))
            export_from_state(workspace, st)
            return JSONResponse({"has_project": True, **_with_urls(st)})

    @app.post("/api/scrub/undo")
    def undo_scrub() -> JSONResponse:
        with work_lock:
            st = _require_state()
            undo_dir = workspace / ".scrub_undo"
            snaps = sorted(undo_dir.glob("snap_*.png")) if undo_dir.exists() else []
            if not snaps:
                raise HTTPException(status_code=400, detail="No scrub brush strokes left to undo.")
            latest = snaps[-1]
            shutil.move(str(latest), str(workspace / "player_map.png"))
            st["scrub_undo_depth"] = len(snaps) - 1
            export_from_state(workspace, st)
            return JSONResponse({"has_project": True, **_with_urls(st)})

    @app.put("/api/state")
    def update_state(req: StateUpdateRequest) -> JSONResponse:
        with work_lock:
            st = _require_state()
            try:
                if req.pins is not None:
                    st["pins"] = [MapPin.from_dict(p).to_dict() for p in req.pins]
                if req.walls is not None:
                    st["walls"] = [WallSegment.from_dict(w).to_dict() for w in req.walls]
                if req.portals is not None:
                    st["portals"] = [Portal.from_dict(p).to_dict() for p in req.portals]
                if req.grid is not None:
                    st["grid"] = GridInfo.from_dict(req.grid).to_dict()
                if req.erase_rects is not None:
                    st.setdefault("params", {})["erase_rects"] = [
                        [int(r[0]), int(r[1]), int(r[2]), int(r[3])]
                        for r in req.erase_rects
                        if len(r) == 4
                    ]
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid state payload: {exc}") from exc
            state_file.write_text(json.dumps(st, indent=2), encoding="utf-8")
            return JSONResponse({"has_project": True, **_with_urls(st)})

    @app.post("/api/export")
    def trigger_export() -> JSONResponse:
        with work_lock:
            st = _require_state()
            try:
                paths = export_from_state(workspace, st)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Export failed: {exc}") from exc
            return JSONResponse(
                {
                    "status": "exported",
                    "files": paths,
                    "downloads": dict(_download_urls),
                }
            )

    @app.post("/api/foundry/push")
    def foundry_push(req: FoundryPushRequest) -> JSONResponse:
        with work_lock:
            st = _require_state()
            player_path = workspace / "player_map.png"
            if not player_path.exists():
                raise HTTPException(status_code=404, detail="player_map.png not found.")
            player_rgb = np.asarray(Image.open(player_path).convert("RGB"), dtype=np.uint8)
            rooms = [RoomEntry.from_dict(r) for r in st.get("rooms", [])]
            pins = [MapPin.from_dict(p) for p in st.get("pins", [])]
            walls = [WallSegment.from_dict(w) for w in st.get("walls", [])]
            portals = [Portal.from_dict(p) for p in st.get("portals", [])]
            grid_info = GridInfo.from_dict(st.get("grid", {}))
            room_polygons = [RoomPolygon.from_dict(rp) for rp in st.get("room_polygons", [])]
            cfg = FoundryPushConfig(
                base_url=req.base_url,
                api_key=req.api_key,
                world_id=req.world_id,
                timeout_s=req.timeout_s,
                verify_status=req.verify_status,
                dry_run=req.dry_run,
            )
            try:
                res = push_to_foundry_v14(
                    cfg,
                    st.get("title", "Adventure"),
                    player_rgb,
                    rooms,
                    pins,
                    walls,
                    portals,
                    grid_info,
                    room_polygons=room_polygons,
                    transport=foundry_transport,
                )
            except DelveForgeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return JSONResponse(res.to_dict())

    @app.get("/api/assets/{filename}")
    def get_asset(filename: str) -> FileResponse:
        safe = Path(filename).name
        if safe not in {"dm_map.png", "player_map.png"}:
            cand = workspace / "candidates" / safe
            if cand.exists() and cand.is_file():
                return FileResponse(cand)
            raise HTTPException(status_code=404, detail="Asset not found.")
        target = workspace / safe
        if not target.exists():
            raise HTTPException(status_code=404, detail="Asset not generated yet.")
        return FileResponse(target, headers={"Cache-Control": "no-store"})

    @app.get("/api/download/{artifact}")
    def download_artifact(artifact: str) -> FileResponse:
        if artifact == "obsidian":
            obs_dir = workspace / "obsidian"
            if not obs_dir.exists():
                raise HTTPException(status_code=404, detail="Obsidian vault has not been exported yet.")
            zip_target = workspace / "obsidian_vault.zip"
            with work_lock:
                with zipfile.ZipFile(zip_target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for item in sorted(obs_dir.rglob("*")):
                        if item.is_file():
                            zf.write(item, item.relative_to(obs_dir).as_posix())
            return FileResponse(
                zip_target,
                media_type="application/zip",
                filename="obsidian_vault.zip",
                headers={"Cache-Control": "no-store"},
            )

        mapping = {
            "dd2vtt": ("map.dd2vtt", "application/json"),
            "foundry": ("foundry_module.zip", "application/zip"),
            "player_map": ("player_map.png", "image/png"),
            "pins": ("pins.json", "application/json"),
        }
        if artifact not in mapping:
            raise HTTPException(status_code=404, detail="Unknown export artifact.")
        fname, media_type = mapping[artifact]
        target = workspace / fname
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"{fname} has not been exported yet.")
        return FileResponse(
            target,
            media_type=media_type,
            filename=fname,
            headers={"Cache-Control": "no-store"},
        )

    return app
