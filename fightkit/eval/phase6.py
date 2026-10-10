"""Phase 6 validation: ``python -m fightkit.eval.phase6``.

(a) **Plumbing test.** Two ground-truth fighters per clip (test-split fighters), landmarks
    projected through a random fixed camera (yaw, pitch, FOV, distance, 30 or 60 fps) with a
    pose-estimator noise model, then everything after detection runs unchanged. Reported: tracking
    (identity switches), reconstruction error after retargeting both sides to the same body,
    bone-length stability, punch-speed preservation of the smoother, relative-position error
    against the camera's pitch, and the Phase 2 recognizer's macro-F1 on reconstructed streams
    against ground-truth streams. This validates the plumbing and the documented error, not the
    pose model: MediaPipe may fail on cartoon renders, so a detector smoke test on rendered frames
    is reported separately and is not a validation.
(b) **Real clips** in ``data/real_clips/*.mp4`` (supplied by the user): detection rate, tracking
    continuity, bone-length stability, overlay videos and, if a ``<clip>.labels.csv`` exists,
    accuracy on the hand-labelled actions. Without clips this section only says so.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.core.canon import canonicalize
from fightkit.core.config import data_path, repo_root
from fightkit.core.log import get_logger
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import J, mediapipe_to_skeleton
from fightkit.core.techniques import load_techniques
from fightkit.eval import recognition as R
from fightkit.eval.phase2 import ci95
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.fighters import FighterProfile, load_catalog
from fightkit.gen.synthesize import synthesize
from fightkit.video.camera import PinholeCamera, random_camera
from fightkit.video.label import read_labels, score_labels, segments_from_frames
from fightkit.video.pipeline import PipelineConfig, StreamResult, from_detections, run_video
from fightkit.video.recognize import load_recognizer, recognize
from fightkit.video.retarget import DEFAULT_HEIGHT, retarget
from fightkit.video.synth import NoiseModel, skeleton_to_mediapipe, synthetic_detections

log = get_logger("eval.phase6")
BONES = [(1, 4), (4, 7), (2, 5), (5, 8), (16, 18), (18, 20), (17, 19), (19, 21)]  # hip-knee ... arm


@dataclass
class Scene:
    """Ground truth of one clip: scene-frame joints, labels and stance paths of both fighters."""

    joints: np.ndarray  # (T, 2, 24, 3)
    tech: np.ndarray  # (T, 2)
    stance: np.ndarray  # (T, 2, 2)


def make_scene(fighters: list[FighterProfile], seed: int, n_frames: int, ts, cat) -> Scene:
    rng = make_rng(seed)
    i, j = rng.choice(len(fighters), size=2, replace=False)
    a, b = fighters[int(i)], fighters[int(j)]
    fight = simulate_fight(a, b, n_frames, rng, cat, ts)
    ma = synthesize(
        fight.subject, a.make_body(), rng, n_frames, fight.subject_root0, fight.subject_heading0, ts
    )
    mb = synthesize(
        fight.partner, b.make_body(), rng, n_frames, fight.partner_root0, fight.partner_heading0, ts
    )
    return Scene(
        np.stack([ma.joints, mb.joints], 1).astype(np.float64),
        np.stack([ma.tech, mb.tech], 1),
        np.stack([ma.stance_xz, mb.stance_xz], 1),
    )


def upsample(x: np.ndarray, factor: int) -> np.ndarray:
    """Linear temporal upsampling along axis 0 (a 60 fps camera filming the 30 fps ground truth)."""
    n = x.shape[0]
    s = np.arange((n - 1) * factor + 1) / factor
    lo = np.minimum(np.floor(s).astype(int), n - 1)
    hi = np.minimum(lo + 1, n - 1)
    w = (s - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return (1 - w) * x[lo] + w * x[hi]


def framed_camera(rng: np.random.Generator, joints: np.ndarray) -> PinholeCamera:
    """A random camera in which both fighters' hips stay inside the image at least 99% of frames."""
    pel = joints[:, :, 0]
    centre = pel[..., [0, 2]].mean((0, 1))
    spread = float(np.ptp(pel[..., [0, 2]].reshape(-1, 2), axis=0).max())
    for _ in range(60):
        cam = random_camera(rng, centre, spread=0.5 * spread)
        uv, z = cam.project(pel)
        inside = (
            (uv[..., 0] > 40)
            & (uv[..., 0] < cam.size[0] - 40)
            & (uv[..., 1] > 60)
            & (uv[..., 1] < cam.size[1] - 40)
            & (z > 1.0)
        )
        if inside.mean() > 0.99:
            return cam
    return cam


def identity_map(res: StreamResult, frames, cam: PinholeCamera, gt: np.ndarray, factor: int):
    """Slot -> ground-truth fighter by image position, and the number of identity switches."""
    hips, _ = cam.project(0.5 * (gt[:, :, J["l_hip"]] + gt[:, :, J["r_hip"]]))  # (T, 2, 2)
    seq: list[list[int]] = [[], []]
    for t, row in enumerate(res.assign):
        for k in range(2):
            if row[k] < 0:
                continue
            d = frames[t][row[k]].img
            hip = d[[23, 24], :2].mean(0)
            seq[k].append(int(np.linalg.norm(hips[t // factor] - hip, axis=-1).argmin()))
    mapping, switches = [], 0
    for s in seq:
        mapping.append(int(np.bincount(s, minlength=2).argmax()) if s else -1)
        switches += int((np.diff(s) != 0).sum()) if len(s) > 1 else 0
    acc = float(
        np.mean([np.mean(np.array(s) == m) for s, m in zip(seq, mapping, strict=True) if s])
    )
    return mapping, switches, acc


def bone_cv(skel: np.ndarray) -> float:
    """Mean coefficient of variation of bone length over time, across the main limb bones."""
    from fightkit.core.skeleton import PARENTS

    cvs = []
    for c in range(1, 24):
        L = np.linalg.norm(skel[:, c] - skel[:, PARENTS[c]], axis=-1)
        if L.mean() > 0.02:
            cvs.append(L.std() / L.mean())
    return float(np.mean(cvs))


def wrist_peak(x: np.ndarray, fps: float = 30.0) -> float:
    v = np.linalg.norm(np.diff(x[:, [J["l_wrist"], J["r_wrist"]]], axis=0), axis=-1) * fps
    return float(np.percentile(v.max(-1), 99.5))


def run_clip(scene: Scene, seed: int, fps: int, noise: NoiseModel, cfg: PipelineConfig):
    """Detections from a random camera, then the pipeline; returns what the metrics need."""
    rng = make_rng(seed, "cam")
    factor = fps // 30
    gt = upsample(scene.joints, factor) if factor > 1 else scene.joints
    cam = framed_camera(rng, gt)
    frames = synthetic_detections(gt, cam, noise, make_rng(seed, "det"))
    res = from_detections(frames, float(fps), cam.size, cfg)
    return res, frames, cam, gt


def clip_metrics(res: StreamResult, frames, cam, gt, scene: Scene, factor: int) -> dict[str, Any]:
    mapping, switches, acc = identity_map(res, frames, cam, gt, factor)
    out: dict[str, Any] = {
        "pitch_deg": float(np.degrees(cam.pitch)),
        "id_switches": switches,
        "id_accuracy": acc,
        "mapping_ok": bool(sorted(mapping) == [0, 1]),
        "detection_rate": res.stats["detection_rate"],
        "both_tracked": res.stats["both_tracked"],
        "tracked_after_fill": res.stats["tracked_after_fill"],
    }
    if not out["mapping_ok"]:
        return out
    n = min(len(res.canonical), len(scene.joints))
    errs, dist_err, dist_gt, conf, jnt, speed_ratio = [], [], [], [], [], []
    for k in range(2):
        g = scene.joints[:n, mapping[k]]
        g_rel = retarget(g - g[:, :1], DEFAULT_HEIGHT)
        speed_ratio.append(wrist_peak(res.canonical[:n, k]) / wrist_peak(g_rel))
        e = np.linalg.norm(res.canonical[:n, k] - canonicalize(g_rel), axis=-1)[:, 1:]
        errs.append(e.mean())
        jnt.append(e.mean(0))
    d_est = np.linalg.norm(res.stance_xz[:n, 0] - res.stance_xz[:n, 1], axis=-1)
    d_gt = np.linalg.norm(scene.stance[:n, 0] - scene.stance[:n, 1], axis=-1)
    good = res.spacing_conf[:n] > 0.05
    if good.any():
        dist_err, dist_gt = (d_est - d_gt)[good], d_gt[good]
        conf = res.spacing_conf[:n][good]
        out.update(
            dist_mae_m=float(np.abs(dist_err).mean()),
            dist_rel_err=float(np.mean(np.abs(dist_err) / np.maximum(dist_gt, 0.3))),
            dist_bias_m=float(dist_err.mean()),
            conf_mean=float(conf.mean()),
            camera_height_est=res.stats["camera_height_m"],
            camera_height_true=float(cam.eye[1]),
            pitch_est_deg=res.stats["camera_pitch_deg"],
        )
    out["mpjpe_cm"] = float(np.mean(errs) * 100)
    out["noisy_wrist_peak_ratio"] = float(np.mean(speed_ratio))
    out["per_joint_cm"] = (np.mean(jnt, 0) * 100).tolist()
    out["mapping"] = mapping
    return out


def speed_preservation(scene: Scene, seed: int, cfg: PipelineConfig) -> dict[str, float]:
    """Noise-free input: how much of the wrist peak speed the smoother keeps (blur check)."""
    clean = NoiseModel(
        lateral_sigma=0,
        pixel_sigma=0,
        tip_dropout=0,
        miss_rate=0,
        ghost_rate=0,
        occlusion_iou=2,
    )
    rng = make_rng(seed, "cam")
    cam = framed_camera(rng, scene.joints)
    frames = synthetic_detections(scene.joints, cam, clean, make_rng(seed, "det"))
    on = from_detections(frames, 30.0, cam.size, cfg)
    off = from_detections(frames, 30.0, cam.size, PipelineConfig(smooth=False, tracker=cfg.tracker))
    return {
        "raw": float(np.mean([wrist_peak(off.canonical[:, k]) for k in range(2)])),
        "smoothed": float(np.mean([wrist_peak(on.canonical[:, k]) for k in range(2)])),
    }


def macro_f1(conf: np.ndarray) -> float:
    return float(R.frame_macro_f1(conf)[0])


def recognition_f1(results: list[dict], models) -> dict[str, Any]:
    """Frame macro-F1 per input (ground truth, reconstructed pose-only, reconstructed + spacing)."""
    K = len(load_techniques())
    out: dict[str, list[float]] = {"gt_pose": [], "recon_pose": [], "recon_space": []}
    for model, stats in models:
        conf = {k: np.zeros((K, K), dtype=np.int64) for k in out}
        for r in results:
            if "mapping" not in r:
                continue
            sc, res = r["scene"], r["res"]
            n = min(len(res.canonical), len(sc.joints))
            for k in range(2):
                y = sc.tech[:n, r["mapping"][k]]
                inputs = {
                    "gt_pose": recognize(
                        model, stats, sc.joints[:n, r["mapping"][k]].astype(np.float32)
                    ),
                    "recon_pose": recognize(model, stats, res.world[:n, k].astype(np.float32)),
                    "recon_space": recognize(
                        model,
                        stats,
                        res.world[:n, k].astype(np.float32),
                        res.spacing[:n, k].astype(np.float32),
                    ),
                }
                for name, pred in inputs.items():
                    conf[name] += R.confusion(y[None], pred["tech"][None], K)
        for name in out:
            out[name].append(macro_f1(conf[name]))
    return {
        k: dict(zip(("mean", "ci95"), ci95(v), strict=True), per_seed=v) for k, v in out.items()
    }


def detector_smoke(ts) -> dict[str, Any]:
    """MediaPipe on rendered fighters (cartoons are out of distribution: not a validation).

    Still useful for two things: the detector wrapper runs end to end, and with a known camera the
    world-landmark axes can be checked against ground truth (x right, y down, z away) at seven
    azimuths. Pose error after adapter, pelvis seating and retarget is reported for context.
    """
    from fightkit.render.raster import Camera, render_frame
    from fightkit.video.detect import PoseDetector
    from fightkit.video.pipeline import seat_pelvis

    model = repo_root() / "models" / "pose_landmarker_full.task"
    if not model.exists():
        return {"status": "model file missing (models/pose_landmarker_full.task)"}
    fighters = [
        FighterProfile.from_dict(d)
        for d in json.loads((data_path("data/fightkit_v1") / "fighters.json").read_text())
    ]
    val = [f for f in fighters if f.split == "val"]
    sc = make_scene(val, 9000, 300, ts, load_catalog())
    n = n_det = 0
    corr, err = [], []
    with PoseDetector(model) as det:
        for az in (0.4, 1.2, 2.0, 2.8, 3.6, 4.4, 5.2):
            for t in range(0, 300, 25):
                cam = Camera(azimuth=az, distance=3.5)
                img = render_frame(sc.joints[t, 0], cam=cam, size=(640, 480))
                found = det.detect(np.ascontiguousarray(img[:, :, ::-1]), 33 * n + 1)
                n += 1
                if not found:
                    continue
                n_det += 1
                d = found[0]
                gt = skeleton_to_mediapipe(sc.joints[t : t + 1, 0])[0]
                _, right, up, fwd = cam.basis()
                rel = gt - 0.5 * (gt[23] + gt[24])
                gt_cam = np.stack([rel @ right, -(rel @ up), rel @ fwd], -1)
                m = d.vis > 0.5
                corr.append([np.corrcoef(d.world[m, a], gt_cam[m, a])[0, 1] for a in range(3)])
                est = retarget(
                    seat_pelvis(mediapipe_to_skeleton(d.world[None], y_down=True)), 1.75, True
                )
                ref = retarget(sc.joints[t : t + 1, 0] - sc.joints[t : t + 1, 0, :1], 1.75)
                err.append(
                    np.linalg.norm(canonicalize(est) - canonicalize(ref), axis=-1)[0, 1:].mean()
                )
    c = np.array(corr)
    return {
        "status": "ran",
        "frames": n,
        "frames_with_a_detection": n_det,
        "world_axis_correlation_x_y_z": c.mean(0).tolist(),
        "frames_with_axis_corr_above_0.5": (c > 0.5).mean(0).tolist(),
        "pose_error_cm_on_renders_mean": float(np.mean(err) * 100),
        "note": "cartoon renders; checks the axis convention, not accuracy on real fighters",
    }


def render_video_check(out: Path, ts) -> dict[str, Any]:
    """Whole video path on a rendered two-fighter clip: file -> MediaPipe -> tracking -> overlay.

    Cartoon renders are out of distribution for MediaPipe, so the detection and tracking numbers
    say nothing about real footage; this only proves that the file path runs end to end.
    """
    import cv2

    from fightkit.render.raster import Camera, render_frame

    model = repo_root() / "models" / "pose_landmarker_full.task"
    if not model.exists():
        return {"status": "model file missing (models/pose_landmarker_full.task)"}
    fighters = [
        FighterProfile.from_dict(d)
        for d in json.loads((data_path("data/fightkit_v1") / "fighters.json").read_text())
    ]
    sc = make_scene([f for f in fighters if f.split == "val"], 9001, 150, ts, load_catalog())
    mid = 0.5 * (sc.joints[0, 0, 0, [0, 2]] + sc.joints[0, 1, 0, [0, 2]])
    d = sc.joints[0, 1, 0, [0, 2]] - sc.joints[0, 0, 0, [0, 2]]
    cam = Camera(
        azimuth=float(np.arctan2(d[0], -d[1])),
        elevation=0.12,
        distance=6.5,
        fov=0.6,
        target=(float(mid[0]), 0.95, float(mid[1])),
    )
    clip = data_path("data/fightkit_v1").parent / "render_clip.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for t in range(len(sc.joints)):
        img = render_frame(sc.joints[t, 0], cam=cam, size=(960, 540), follow=False)
        img = render_frame(
            sc.joints[t, 1], cam=cam, size=(960, 540), canvas=img, follow=False, ground=False
        )
        w.write(img)
    w.release()
    res = run_video(clip, overlay=out / "phase6_overlay_render.mp4")
    return {
        "status": "ran",
        "frames": len(sc.joints),
        "detection_rate": res.stats["detection_rate"],
        "both_fighters_tracked": res.stats["both_tracked"],
        "note": "rendered capsule figures, not footage: no claim about real video",
    }


def real_clips(models, out: Path) -> dict[str, Any]:
    folder = data_path("data/real_clips")
    clips = sorted(folder.glob("*.mp4")) + sorted(folder.glob("*.mov")) if folder.exists() else []
    if not clips:
        return {"status": "no clips supplied: data/real_clips/ is empty or missing"}
    report: dict[str, Any] = {"status": "ran", "clips": {}}
    ts = load_techniques()
    model, stats = models[0]
    for c in clips:
        res = run_video(c, overlay=out / f"phase6_overlay_{c.stem}.mp4")
        entry: dict[str, Any] = {k: float(v) for k, v in res.stats.items()}
        entry["bone_cv"] = [bone_cv(res.world[:, k]) for k in range(2)]
        labels_csv = c.with_suffix(".labels.csv")
        if labels_csv.exists():
            from fightkit.video.detect import video_info

            labels = read_labels(labels_csv)
            fps = video_info(c).fps
            pred = [
                s
                for k in range(2)
                for s in segments_from_frames(
                    recognize(model, stats, res.world[:, k], res.spacing[:, k])["tech"]
                )
            ]
            entry["labels"] = score_labels(pred, labels, fps, 30.0, ts)
        report["clips"][c.name] = entry
    return report


def plumbing(noise: NoiseModel, n_clips: int, n_frames: int, models, test, ts, cat, base_seed: int):
    """Run ``n_clips`` random-camera clips at one noise level and aggregate every metric."""
    cfg = PipelineConfig()
    results: list[dict] = []
    for c in range(n_clips):
        fps = 60 if c % 3 == 2 else 30
        scene = make_scene(test, base_seed + c, n_frames, ts, cat)
        res, frames, cam, gt = run_clip(scene, base_seed + c, fps, noise, cfg)
        m = clip_metrics(res, frames, cam, gt, scene, fps // 30)
        m.update(fps=fps, scene=scene, res=res)
        results.append(m)
        log.info(
            "clip %d fps %d: id sw %d, mpjpe %.1f cm, dist mae %s",
            c,
            fps,
            m["id_switches"],
            m.get("mpjpe_cm", float("nan")),
            f"{m['dist_mae_m']:.2f} m" if "dist_mae_m" in m else "n/a",
        )
    ok = [r for r in results if "mpjpe_cm" in r]
    pitch = np.array([r["pitch_deg"] for r in ok])
    dist = np.array([r.get("dist_mae_m", np.nan) for r in ok])
    rel = np.array([r.get("dist_rel_err", np.nan) for r in ok])
    bins = {
        "|pitch| < 3": np.abs(pitch) < 3,
        "3-6": (np.abs(pitch) >= 3) & (np.abs(pitch) < 6),
        ">= 6": np.abs(pitch) >= 6,
    }
    speed = [
        speed_preservation(results[i]["scene"], base_seed + i, cfg) for i in range(min(8, n_clips))
    ]
    conf = np.array([r.get("conf_mean", np.nan) for r in ok])
    good = np.isfinite(dist) & np.isfinite(conf)
    return {
        "n_clips": len(results),
        "frames_per_clip": n_frames,
        "fps_mix": {
            "30": sum(r["fps"] == 30 for r in results),
            "60": sum(r["fps"] == 60 for r in results),
        },
        "noise": noise.__dict__,
        "tracking": {
            "id_switches_per_clip_mean": float(np.mean([r["id_switches"] for r in results])),
            "clips_with_a_switch": int(sum(r["id_switches"] > 0 for r in results)),
            "identity_mapping_failures": int(sum(not r["mapping_ok"] for r in results)),
            "id_accuracy_mean": float(np.mean([r["id_accuracy"] for r in results])),
            "detection_rate_mean": float(np.mean([r["detection_rate"] for r in results])),
            "both_tracked_mean": float(np.mean([r["both_tracked"] for r in results])),
            "tracked_after_gap_fill_mean": float(
                np.mean([r["tracked_after_fill"] for r in results])
            ),
        },
        "reconstruction": {
            "mpjpe_cm_mean": float(np.mean([r["mpjpe_cm"] for r in ok])),
            "mpjpe_cm_median": float(np.median([r["mpjpe_cm"] for r in ok])),
            "mpjpe_cm_p90": float(np.percentile([r["mpjpe_cm"] for r in ok], 90)),
            "per_joint_cm": np.mean([r["per_joint_cm"] for r in ok], 0).tolist(),
        },
        "noisy_wrist_peak_speed_vs_truth": float(
            np.mean([r["noisy_wrist_peak_ratio"] for r in ok])
        ),
        "smoother_peak_wrist_speed": {
            "raw_m_s": float(np.mean([s["raw"] for s in speed])),
            "smoothed_m_s": float(np.mean([s["smoothed"] for s in speed])),
            "kept": float(np.mean([s["smoothed"] / s["raw"] for s in speed])),
        },
        "relative_position": {
            "dist_mae_m_median": float(np.nanmedian(dist)),
            "dist_mae_m_mean": float(np.nanmean(dist)),
            "dist_rel_err_median": float(np.nanmedian(rel)),
            "confidence_vs_error_corr": float(np.corrcoef(conf[good], dist[good])[0, 1])
            if good.sum() > 3
            else None,
            "by_pitch": {
                k: {
                    "n": int(v.sum()),
                    "dist_mae_m_median": float(np.nanmedian(dist[v])) if v.any() else None,
                }
                for k, v in bins.items()
            },
            "pitch_est_vs_true_deg": [
                [r.get("pitch_est_deg"), r["pitch_deg"]] for r in ok[:12] if "pitch_est_deg" in r
            ],
            "camera_height_est_vs_true": [
                [r.get("camera_height_est"), r.get("camera_height_true")] for r in ok[:12]
            ],
        },
        "recognition_macro_f1": recognition_f1(results, models),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=int, default=30)
    ap.add_argument("--harsh-clips", type=int, default=12)
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ts, cat = load_techniques(), load_catalog()
    root = data_path("data/fightkit_v1")
    fighters = [
        FighterProfile.from_dict(d) for d in json.loads((root / "fighters.json").read_text())
    ]
    test = [f for f in fighters if f.split == "test"]
    models = [
        load_recognizer(repo_root() / f"checkpoints/recognizer/tcn_s{s}/best.pt")
        for s in a.seeds.split(",")
    ]
    report: dict[str, Any] = {"plumbing": {}}
    for tag, noise, n in (
        ("matched_noise", NoiseModel(), a.clips),
        ("harsh_noise", NoiseModel(lateral_sigma=0.02), a.harsh_clips),
    ):
        if n > 0:
            report["plumbing"][tag] = plumbing(noise, n, a.frames, models, test, ts, cat, 7000)
    report["detector_smoke_on_renders"] = detector_smoke(ts)
    report["video_path_on_renders"] = render_video_check(out, ts)
    report["real_clips"] = real_clips(models, out)
    (out / "phase6_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    log.info("wrote %s", out / "phase6_metrics.json")


if __name__ == "__main__":
    main()
