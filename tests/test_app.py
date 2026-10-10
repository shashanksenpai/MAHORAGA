"""Phase 7 app: JSON cleaning, scene analysis on a synthetic fight, and the HTTP API."""

import base64
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fightkit.app import analysis
from fightkit.app.server import STATIC, clean, create_app
from fightkit.core.config import data_path, repo_root

NEEDS = [
    repo_root() / "checkpoints" / "recognizer" / "tcn_s0" / "best.pt",
    repo_root() / "checkpoints" / "recognizer" / "segnet_final_s0" / "best.pt",
    data_path("data/fightkit_v1") / "tokens" / "sim_train.npz",
]
models = pytest.mark.skipif(
    not all(p.exists() for p in NEEDS), reason="trained checkpoints / prototypes not present"
)


def test_clean_turns_nan_and_numpy_into_strict_json() -> None:
    out = clean(
        {"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(2), float("inf")], 3: (1, 2)}
    )
    assert out == {"a": None, "b": 1.5, "c": [2, None], "3": [1, 2]}
    json.dumps(out, allow_nan=False)


def test_static_assets_are_vendored_for_offline_use() -> None:
    assert (STATIC / "vendor" / "three.module.min.js").stat().st_size > 400_000
    assert (STATIC / "vendor" / "OrbitControls.js").exists()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html  # nothing fetched from the network
    assert "/static/vendor/three.module.min.js" in html


def test_runs_cut_flicker_and_cover_the_clip() -> None:
    tech = np.array([0] * 10 + [5] * 12 + [7] * 2 + [5] * 6 + [0] * 10)
    runs = analysis._runs(tech)
    assert runs[0][0] == 0 and runs[-1][1] == len(tech) - 1
    assert all(b >= a for a, b, _ in runs)
    assert all(runs[i][1] + 1 == runs[i + 1][0] for i in range(len(runs) - 1))
    assert [c for _, _, c in runs] == [0, 5, 0]  # the 2-frame blip of technique 7 is absorbed


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_status_and_index(client) -> None:
    assert client.get("/").status_code == 200
    st = client.get("/api/status").json()
    assert set(st) == {"recognizer", "segment_encoder", "pose_model", "dataset"}


@models
def test_synthetic_analysis_end_to_end(client) -> None:
    r = client.post("/api/synthetic", json={"seed": 3, "frames": 300})
    assert r.status_code == 200
    d = r.json()
    assert d["n_frames"] == 300 and len(d["fighters"]) == 2 and d["spacing_used"] is True
    f = d["fighters"][0]
    assert f["frame_accuracy_vs_truth"] > 0.85
    assert f["moves"] and f["forecast"] and f["counters"] and "speed" in f["card"]
    g = f["geometry"]
    caps = np.frombuffer(base64.b64decode(g["b64"]), dtype="<i2").reshape(g["shape"]) / 1000.0
    assert caps.shape[0] == 300 and caps.shape[2] == 8 and np.abs(caps).max() < 30
    assert len(d["capsule_parts"]) == g["shape"][1]
    json.dumps(d, allow_nan=False)  # strictly valid JSON, NaN already removed
    exp = client.get(f"/api/export/{d['id']}")
    assert exp.status_code == 200 and "geometry" not in exp.json()["fighters"][0]
    assert "geometry" in client.get(f"/api/export/{d['id']}?geometry=true").json()["fighters"][0]
    assert client.get(f"/api/result/{d['id']}").json()["id"] == d["id"]
    assert client.get("/api/result/nope").status_code == 404


@models
def test_live_sim_reports_health_and_difficulty_changes_the_fight(client) -> None:
    easy = client.post("/api/sim", json={"style": "boxing_orthodox", "d": 0.0, "seed": 4}).json()
    hard = client.post("/api/sim", json={"style": "boxing_orthodox", "d": 1.0, "seed": 4}).json()
    for r in (easy, hard):
        assert r["source"] == "sim" and len(r["health"]) == 2 and r["final_health"]
        assert math.isclose(r["health"][0][0], 100.0, abs_tol=1.0)
    assert easy["ai_actions"] != hard["ai_actions"]
    assert client.post("/api/sim", json={"style": "no_such_style"}).status_code == 400


@models
def test_bvh_upload_and_rename(client, tmp_path) -> None:
    from tests.test_bvh_label import make_bvh

    text = make_bvh([{}] * 60)
    r = client.post("/api/bvh?name=rest.bvh", content=text)
    assert r.status_code == 200 and len(r.json()["fighters"]) == 1
    assert client.post("/api/bvh?name=bad.bvh", content="not a bvh").status_code == 400
    svc = analysis.services()
    svc.vocab.path = tmp_path / "vocab_user.json"
    ok = client.post("/api/rename", json={"provisional": "unknown_1", "name": "spinning elbow"})
    assert ok.status_code == 200 and svc.vocab.display("unknown_1") == "spinning elbow"
    assert client.post("/api/rename", json={"provisional": "jab", "name": "x"}).status_code == 400
