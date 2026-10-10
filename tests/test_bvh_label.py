"""Phase 6 sensor input (BVH importer) and the real-clip labelling helper."""

import numpy as np
import pytest

from fightkit.core.skeleton import JOINT_NAMES, PARENTS, Body, J, rest_offsets
from fightkit.video.bvh import forward_kinematics, load_bvh, parse_bvh
from fightkit.video.label import (
    LabelSession,
    Segment,
    read_labels,
    score_labels,
    segments_from_frames,
    write_labels,
)

MIXAMO = {
    "pelvis": "Hips",
    "spine1": "Spine",
    "spine2": "Spine1",
    "spine3": "Spine2",
    "neck": "Neck",
    "head": "Head",
}
for _s, _side in (("l", "Left"), ("r", "Right")):
    MIXAMO.update(
        {
            f"{_s}_hip": f"{_side}UpLeg",
            f"{_s}_knee": f"{_side}Leg",
            f"{_s}_ankle": f"{_side}Foot",
            f"{_s}_foot": f"{_side}ToeBase",
            f"{_s}_collar": f"{_side}Shoulder",
            f"{_s}_shoulder": f"{_side}Arm",
            f"{_s}_elbow": f"{_side}ForeArm",
            f"{_s}_wrist": f"{_side}Hand",
        }
    )


def make_bvh(
    frames: list[dict[str, tuple[float, float, float]]],
    frame_time: float = 1 / 30,
    unit: float = 100.0,
    drop: tuple[str, ...] = (),
    root_xyz: tuple[float, float, float] = (0.0, 99.0, 0.0),
) -> str:
    """BVH text of the rest skeleton in Mixamo names (hands as End Sites); ``frames`` hold
    per-joint (z, x, y) rotation degrees. ``unit`` converts metres to file units."""
    off = rest_offsets(Body(height=1.75)) * unit
    kids: dict[int, list[int]] = {i: [] for i in range(24)}
    for c, p in enumerate(PARENTS):
        if p >= 0:
            kids[p].append(c)
    names = {
        i: "mixamorig:" + MIXAMO[JOINT_NAMES[i]] for i in range(24) if JOINT_NAMES[i] in MIXAMO
    }
    order: list[int] = []
    lines: list[str] = ["HIERARCHY"]

    def emit(i: int, depth: int) -> None:
        pad = "  " * depth
        tag = "ROOT" if i == 0 else "JOINT"
        order.append(i)
        lines.append(f"{pad}{tag} {names[i]}")
        lines.append(f"{pad}{{")
        o = off[i] if i else np.zeros(3)
        lines.append(f"{pad}  OFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}")
        chans = (
            "Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            if i == 0
            else "Zrotation Xrotation Yrotation"
        )
        lines.append(f"{pad}  CHANNELS {6 if i == 0 else 3} {chans}")
        real = [
            c
            for c in kids[i]
            if JOINT_NAMES[c] in MIXAMO
            and names[c] not in drop
            and "mixamorig:" + MIXAMO[JOINT_NAMES[c]] not in drop
        ]
        for c in real:
            emit(c, depth + 1)
        if not real:
            hand = (
                off[J["l_hand"]] if JOINT_NAMES[i].endswith("wrist") else np.array([0.0, -5.0, 0.0])
            )
            lines.extend(
                [
                    f"{pad}  End Site",
                    f"{pad}  {{",
                    f"{pad}    OFFSET {hand[0]:.4f} {hand[1]:.4f} {hand[2]:.4f}",
                    f"{pad}  }}",
                ]
            )
        lines.append(f"{pad}}}")

    emit(0, 0)
    lines.extend(["MOTION", f"Frames: {len(frames)}", f"Frame Time: {frame_time:.6f}"])
    for fr in frames:
        row = [*root_xyz, *fr.get("mixamorig:Hips", (0.0, 0.0, 0.0))]
        for i in order[1:]:
            row += list(fr.get(names[i], (0.0, 0.0, 0.0)))
        lines.append(" ".join(f"{v:.5f}" for v in row))
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- parsing / FK
def test_parse_and_forward_kinematics_reproduce_the_rest_pose() -> None:
    clip = parse_bvh(make_bvh([{}] * 3))
    assert clip.names[0] == "mixamorig:Hips" and clip.parents[0] == -1
    assert clip.data.shape == (
        3,
        6 + 3 * (len([n for n in clip.names if not n.endswith("End")]) - 1),
    )
    pos = forward_kinematics(clip)
    n = {name: i for i, name in enumerate(clip.names)}
    knee = pos[0, n["mixamorig:LeftLeg"]] - pos[0, n["mixamorig:LeftUpLeg"]]
    assert np.allclose(knee, [0, -0.43 * 1.75 / 1.72 * 100, 0], atol=1e-2)


def test_euler_rotation_swings_the_arm_forward() -> None:
    fr = [{"mixamorig:LeftArm": (90.0, 0.0, 0.0)}]  # about z by 90 degrees: hanging arm points +x
    out = load_bvh(make_bvh(fr))
    j = out["joints"][0]
    arm = j[J["l_wrist"]] - j[J["l_shoulder"]]
    upper_plus_fore = (0.30 + 0.27) * 1.75 / 1.72
    assert np.allclose(arm, [upper_plus_fore, 0, 0], atol=2e-3)


def test_load_converts_units_resamples_and_fills_optional_joints() -> None:
    out = load_bvh(make_bvh([{}] * 60, frame_time=1 / 60, unit=100.0))
    j = out["joints"]
    assert out["fps"] == 30.0 and abs(len(j) - 30) <= 1 and abs(out["scale"] - 0.01) < 1e-12
    assert np.isfinite(j).all() and abs(j[..., 1].min()) < 1e-6  # feet on the ground
    height = j[0, J["head"], 1] - j[0, J["l_ankle"], 1]
    assert 1.4 < height + 0.2 < 2.0  # roughly a person, in metres
    # hand joints (End Sites) and the three spine slots all exist
    assert np.linalg.norm(j[0, J["l_hand"]] - j[0, J["l_wrist"]]) > 0.03


def test_z_up_files_are_rotated_to_y_up() -> None:
    fr = [{"mixamorig:Hips": (0.0, 90.0, 0.0)}]  # roll the whole body so its head points along +z
    j = load_bvh(make_bvh(fr, root_xyz=(0.0, 0.0, 99.0)))["joints"][0]
    assert j[J["head"], 1] > j[J["pelvis"], 1] + 0.4


def test_missing_mandatory_joint_is_reported() -> None:
    with pytest.raises(ValueError, match="neck"):
        load_bvh(make_bvh([{}], drop=("mixamorig:Neck",)))
    with pytest.raises(ValueError):
        parse_bvh(  # 3 values where 2 frames of 3 channels need 6
            "\n".join(
                [
                    "HIERARCHY",
                    "ROOT A",
                    "{",
                    "OFFSET 0 0 0",
                    "CHANNELS 3 Xposition Yposition Zposition",
                ]
                + ["}", "MOTION", "Frames: 2", "Frame Time: 0.03", "1 2 3"]
            )
        )


# ----------------------------------------------------------------------------- labelling
def test_label_session_csv_round_trip_and_validation(tmp_path) -> None:
    s = LabelSession()
    s.mark_start(30)
    seg = s.mark_end(12, "jab")  # frames may be marked in either order
    assert seg == Segment(12, 30, "jab")
    with pytest.raises(ValueError):
        s.mark_end(40, "jab")  # no open start
    s.mark_start(50)
    with pytest.raises(ValueError):
        s.mark_end(60, "not_a_technique")
    s.mark_end(60, "cross")
    f = tmp_path / "x.labels.csv"
    write_labels(f, s.segments)
    assert f.read_text().splitlines()[0] == "start_frame,end_frame,action"
    assert read_labels(f) == sorted(s.segments, key=lambda q: q.start)
    assert s.undo() == Segment(50, 60, "cross") and len(s.segments) == 1


def test_score_labels_matches_overlap_and_class() -> None:
    from fightkit.core.techniques import load_techniques

    ts = load_techniques()
    jab, cross = ts.index["jab"], ts.index["cross"]
    labels = [Segment(30, 44, "jab"), Segment(90, 104, "cross"), Segment(200, 210, "jab")]
    # a 60 fps video: labels in video frames, predictions in 30 fps stream frames
    pred = [(15, 22, jab), (45, 52, jab), (300, 305, cross)]
    r = score_labels(pred, labels, video_fps=60.0, ts=ts)
    assert r["n_labels"] == 3 and abs(r["found"] - 2 / 3) < 1e-9
    assert abs(r["correct"] - 1 / 3) < 1e-9 and abs(r["accuracy_when_found"] - 0.5) < 1e-9


def test_segments_from_frames_skips_idle_and_guard() -> None:
    tech = np.array([0, 0, 5, 5, 5, 1, 1, 7, 7, 0])
    assert segments_from_frames(tech) == [(2, 4, 5), (7, 8, 7)]
