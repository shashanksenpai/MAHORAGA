"""FastAPI server for the local app: ``python -m fightkit.app`` (offline, one process).

Implements the Phase 7 app backend. Serves the single-page viewer from ``static/`` (Three.js is
vendored there) and a small JSON API: synthetic fights, video upload (background job), BVH upload,
the live sim, renaming of provisional moves, and JSON export. Uploads are raw request bodies, so
no multipart dependency. Results live in memory (the last few analyses).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fightkit.app import analysis
from fightkit.core.config import data_path, repo_root

STATIC = Path(__file__).parent / "static"
MAX_RESULTS = 6
MAX_UPLOAD = 400 * 1024 * 1024


def clean(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf become null, numpy scalars become Python numbers."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if hasattr(obj, "tolist"):
        return clean(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class SyntheticReq(BaseModel):
    seed: int = 1
    style_a: str | None = None
    style_b: str | None = None
    frames: int = Field(450, ge=90, le=1800)


class SimReq(BaseModel):
    style: str = "boxing_orthodox"
    d: float = Field(0.5, ge=0.0, le=1.0)
    seed: int = 1
    frames: int = Field(900, ge=150, le=1350)


class ArenaReq(BaseModel):
    opponent: str
    rounds: int = Field(4, ge=2, le=6)
    seed: int = Field(1, ge=0, le=99999)


class RenameReq(BaseModel):
    provisional: str
    name: str = Field(min_length=1, max_length=40)


def _arena_options() -> dict[str, Any]:
    """Session options from the environment, for testing the viewer without waiting.

    ``FIGHTKIT_ARENA_EYES=oracle`` skips the recognizer (ground-truth labels between rounds) and
    ``FIGHTKIT_ARENA_EFFORT=quick`` cuts imagined sparring to a few seconds in one process. The
    app as shipped uses neither.
    """
    out: dict[str, Any] = {}
    if os.environ.get("FIGHTKIT_ARENA_EYES") == "oracle":
        out["eyes"] = "oracle"
    if os.environ.get("FIGHTKIT_ARENA_EFFORT") == "quick":
        out["workers"] = 1
        out["learn_effort"] = dict(pop=4, gens=2, eval_seeds=1, frames=300)
    return out


def create_app() -> FastAPI:
    app = FastAPI(title="fightkit")
    results: OrderedDict[str, dict[str, Any]] = OrderedDict()
    jobs: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def store(result: dict[str, Any]) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:10]
        result = clean({"id": rid, **result})
        with lock:
            results[rid] = result
            while len(results) > MAX_RESULTS:
                results.popitem(last=False)
        return result

    def guarded(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except RuntimeError as e:  # a missing checkpoint or model: tell the user what to run
            raise HTTPException(status_code=503, detail=str(e)) from e
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        ck = repo_root() / "checkpoints" / "recognizer"
        need = {
            "recognizer": ck / "tcn_s0" / "best.pt",
            "segment_encoder": ck / "segnet_final_s0" / "best.pt",
            "pose_model": repo_root() / "models" / "pose_landmarker_full.task",
            "dataset": data_path("data/fightkit_v1") / "fighters.json",
        }
        return {k: p.exists() for k, p in need.items()}

    @app.get("/api/styles")
    def styles() -> dict[str, list[str]]:
        svc = guarded(analysis.services)
        return {"styles": sorted({p.style for p in svc.fighters if p.split in ("test", "novel")})}

    @app.post("/api/synthetic")
    def synthetic(req: SyntheticReq) -> JSONResponse:
        def run():
            scene = analysis.scene_from_synthetic(req.seed, req.style_a, req.style_b, req.frames)
            return analysis.analyze(scene)

        return JSONResponse(store(guarded(run)))

    @app.post("/api/bvh")
    async def bvh(request: Request, name: str = "mocap.bvh") -> JSONResponse:
        from fightkit.video.bvh import load_bvh

        text = (await request.body()).decode("utf-8", errors="replace")

        def run():
            clip = load_bvh(text)
            return analysis.analyze(analysis.scene_from_bvh(clip["joints"], name))

        return JSONResponse(store(guarded(run)))

    @app.post("/api/video")
    async def video(
        request: Request, name: str = "clip.mp4", height: float = 1.75
    ) -> dict[str, str]:
        if not 1.2 <= height <= 2.3:
            raise HTTPException(400, "assumed height must be between 1.2 and 2.3 m")
        up = data_path("data/fightkit_v1").parent / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        path = up / f"{uuid.uuid4().hex[:8]}_{Path(name).name}"
        size = 0
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "upload too large")
                f.write(chunk)
        jid = uuid.uuid4().hex[:8]
        jobs[jid] = {"state": "running", "progress": 0.0, "started": time.time()}

        def work() -> None:
            from fightkit.video.pipeline import PipelineConfig, run_video

            def prog(i: int, n: int) -> None:
                jobs[jid]["progress"] = round(0.9 * i / max(n, 1), 3)

            try:
                res = run_video(path, cfg=PipelineConfig(assumed_height=height), progress=prog)
                jobs[jid]["progress"] = 0.92
                scene = analysis.scene_from_stream(res, name, height)
                out = store(analysis.analyze(scene))
                jobs[jid].update(state="done", progress=1.0, result=out["id"])
            except Exception as e:  # noqa: BLE001  (reported to the client, not swallowed)
                jobs[jid].update(state="error", error=f"{type(e).__name__}: {e}")

        threading.Thread(target=work, daemon=True).start()
        return {"job": jid}

    @app.get("/api/job/{jid}")
    def job(jid: str) -> dict[str, Any]:
        if jid not in jobs:
            raise HTTPException(404, "unknown job")
        return jobs[jid]

    @app.post("/api/sim")
    def sim(req: SimReq) -> JSONResponse:
        return JSONResponse(
            store(guarded(analysis.live_sim, req.style, req.d, req.seed, req.frames))
        )

    @app.post("/api/rename")
    def rename(req: RenameReq) -> dict[str, str]:
        svc = guarded(analysis.services)
        try:
            svc.vocab.rename(req.provisional, req.name)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"provisional": req.provisional, "name": req.name}

    @app.get("/api/result/{rid}")
    def result(rid: str) -> JSONResponse:
        if rid not in results:
            raise HTTPException(404, "result expired or unknown")
        return JSONResponse(results[rid])

    @app.get("/api/export/{rid}")
    def export(rid: str, geometry: bool = False) -> Response:
        if rid not in results:
            raise HTTPException(404, "result expired or unknown")
        r = json.loads(json.dumps(results[rid]))
        if not geometry:
            for f in r.get("fighters", []):
                f.pop("geometry", None)
        return Response(
            json.dumps(r, indent=1),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="fightkit_{rid}.json"'},
        )

    # ------------------------------------------------------------------ Mahoraga arena
    fights: dict[str, dict[str, Any]] = {}

    @app.get("/arena", include_in_schema=False)
    def arena_page() -> FileResponse:
        return FileResponse(STATIC / "arena.html")

    @app.get("/api/arena/fighters")
    def arena_fighters() -> dict[str, Any]:
        from fightkit.arena.capability import attack_class
        from fightkit.arena.fighters import load_fighters
        from fightkit.arena.session import world

        w = guarded(world, False)
        out = []
        for s in load_fighters().values():
            moves = sorted({m for _, c in s.combos for m in c}, key=lambda m: m)
            strikes = [m for m in moves if w.registry[m].kind == "strike"]
            kicks = sum(attack_class(w.ts[m]).startswith("kick") for m in strikes)
            out.append(dict(
                id=s.id, name=s.name, style=s.style, color=s.color, body=s.body, moves=moves,
                tempo=s.tempo, range=s.range[0], about=s.about,
                defences=sorted({r for _, resp in s.defense.values() for r in resp}),
                # what the style is made of, read from his kit and his profile
                traits=dict(
                    kicks=round(kicks / max(len(strikes), 1), 2),
                    range=s.range[0], aggression=s.aggression, counter=s.counter,
                    lateral=s.circle, pressure=s.get("pressure"), risk=s.get("risk"),
                    feint=s.get("feint"), inout=s.get("inout"),
                ),
            ))  # fmt: skip
        return {"fighters": out}

    @app.get("/api/arena/capabilities")
    def arena_capabilities() -> dict[str, Any]:
        """The movement capability registry: every technique the rig can do, validated."""
        from fightkit.arena.session import world

        return {"capabilities": guarded(world, False).registry.table()}

    @app.get("/api/arena/body/topology")
    def arena_topology() -> Response:
        """Triangles, skin weights and rig shared by every fighter's mesh (binary)."""
        from fightkit.arena.bodymesh import topology_payload

        return Response(guarded(topology_payload), media_type="application/octet-stream")

    @app.get("/api/arena/body/{fighter_id}")
    def arena_body(fighter_id: str) -> Response:
        """One fighter's fitted mesh, bind joints and landmarks (binary)."""
        from fightkit.arena.bodymesh import body_payload
        from fightkit.arena.fighters import load_fighters
        from fightkit.arena.looks import fitted, look_of

        specs = load_fighters()
        if fighter_id not in specs:
            raise HTTPException(404, "unknown fighter")
        fb = guarded(fitted, fighter_id, specs[fighter_id].make_body())
        return Response(
            body_payload(fb, look_of(fighter_id).get("attire")),
            media_type="application/octet-stream",
        )

    @app.get("/api/arena/lab")
    def arena_lab(
        fighter: str = "mahoraga", moves: str = "jab,cross", opponent: str = "kade",
        level: int = 1, distance: float | None = None,
    ) -> JSONResponse:  # fmt: skip
        """A scripted move sequence for the viewer's move lab (``/arena?lab=...``)."""
        from fightkit.arena.looks import lab_packet

        names = [m for m in moves.split(",") if m]
        try:
            return JSONResponse(
                clean(lab_packet(fighter, names, opponent, level=level, distance=distance))
            )
        except KeyError as e:
            raise HTTPException(400, f"unknown fighter or move: {e}") from e

    @app.get("/api/arena/preview")
    def arena_preview(opponent: str = "kade", seed: int = 1) -> JSONResponse:
        """Round 1 of a matchup on its own (``/arena?preview=kade``): nothing is learned after."""
        from fightkit.arena.session import Session

        sess = guarded(Session, opponent, 2, seed, eyes="oracle")  # no learning: no recognizer
        return JSONResponse(clean(sess.preview()))

    @app.post("/api/arena/start")
    def arena_start(req: ArenaReq) -> dict[str, str]:
        from fightkit.arena.learn import Cancelled
        from fightkit.arena.session import Session

        with lock:  # one fight computes at a time: starting a new one abandons the others
            for old in fights.values():
                if not old["done"]:
                    old["session"].cancel()
        sess = guarded(Session, req.opponent, req.rounds, req.seed, **_arena_options())
        fid = uuid.uuid4().hex[:8]
        rec: dict[str, Any] = {"session": sess, "packets": [], "error": None, "done": False,
                               "stopped": False}  # fmt: skip
        with lock:
            fights[fid] = rec
            while len(fights) > 3:  # keep memory bounded: drop the oldest fight
                fights.pop(next(iter(fights)))

        def work() -> None:
            try:
                for p in sess.rounds():
                    rec["packets"].append(clean(p))
            except Cancelled:
                rec["stopped"] = True
            except Exception as e:  # noqa: BLE001  (reported to the client)
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["done"] = True

        threading.Thread(target=work, daemon=True).start()
        return {"fight": fid}

    @app.post("/api/arena/{fid}/stop")
    def arena_stop(fid: str) -> dict[str, Any]:
        """Abandon a fight: its learning stops at the next checkpoint and it is forgotten."""
        with lock:
            rec = fights.pop(fid, None)
        if rec is None:
            return {"stopped": False}
        rec["session"].cancel()
        return {"stopped": True, "was_computing": not rec["done"]}

    @app.get("/api/arena/active")
    def arena_active() -> dict[str, Any]:
        """How many fights are still computing (0 or 1 when the viewer behaves)."""
        return {"computing": sum(not r["done"] for r in fights.values()), "fights": len(fights)}

    @app.get("/api/arena/{fid}/status")
    def arena_status(fid: str) -> dict[str, Any]:
        rec = fights.get(fid)
        if rec is None:
            raise HTTPException(404, "unknown fight")
        return dict(available=len(rec["packets"]), done=rec["done"], error=rec["error"],
                    stopped=rec["stopped"], stage=rec["session"].status)  # fmt: skip

    @app.get("/api/arena/{fid}/packet/{i}")
    def arena_packet(fid: str, i: int) -> JSONResponse:
        rec = fights.get(fid)
        if rec is None or not 0 <= i < len(rec["packets"]):
            raise HTTPException(404, "not ready")
        return JSONResponse(rec["packets"][i])

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
