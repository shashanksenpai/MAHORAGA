"""BVH motion-capture importer: forward kinematics to the 24-joint skeleton.

Implements the Phase 6 sensor input. ``load_bvh`` parses a Biovision file, runs forward
kinematics, maps joints by name (``bvh_to_skeleton_map``: Mixamo, CMU and generic rigs), fills
the joints a rig may lack (hands, feet, extra spine joints), converts units to metres and the
up axis to y, and resamples to 30 fps. Only single-person, single-fighter mocap is read; the
opponent is absent, so spacing features stay masked. Tested on synthetic BVH text; real mocap
files have not been available to this project.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fightkit.core.skeleton import N_JOINTS, J, bvh_to_skeleton_map

__all__ = ["BvhClip", "forward_kinematics", "load_bvh", "parse_bvh"]

OUT_FPS = 30
_UNIT_GUESSES = (1.0, 0.01, 0.0254, 0.056444)  # metres, centimetres, inches, CMU (inch-based)
_MANDATORY = (
    "pelvis l_hip r_hip l_knee r_knee l_ankle r_ankle neck head "
    "l_shoulder r_shoulder l_elbow r_elbow l_wrist r_wrist"
).split()


@dataclass
class BvhClip:
    """Parsed BVH: hierarchy in file order (parent first) and the motion block."""

    names: list[str]
    parents: list[int]
    offsets: np.ndarray  # (N, 3), file units
    channels: list[list[str]]  # per node; End Sites have none
    frame_time: float
    data: np.ndarray  # (F, total channels)


def parse_bvh(text: str) -> BvhClip:
    """Parse BVH text. End Sites become nodes named ``<parent>End`` with no channels."""
    head, _, motion = text.partition("MOTION")
    if not motion:
        raise ValueError("no MOTION section")
    tokens = re.findall(r"[{}]|[^\s{}]+", head)
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    i = 0
    pending: int | None = None
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            names.append(tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            pending = len(names) - 1
            i += 2
        elif tok == "End" and tokens[i + 1] == "Site":
            par = stack[-1]
            names.append(names[par] + "End")
            parents.append(par)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            pending = len(names) - 1
            i += 2
        elif tok == "{":
            stack.append(pending if pending is not None else stack[-1])
            i += 1
        elif tok == "}":
            stack.pop()
            i += 1
        elif tok == "OFFSET":
            offsets[stack[-1]] = [float(v) for v in tokens[i + 1 : i + 4]]
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            channels[stack[-1]] = tokens[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            i += 1
    m = re.search(r"Frames:\s*(\d+)\s*Frame Time:\s*([0-9.eE+-]+)", motion)
    if not m:
        raise ValueError("missing Frames / Frame Time")
    n_frames, ft = int(m.group(1)), float(m.group(2))
    values = np.array(motion[m.end() :].split(), dtype=np.float64)
    n_ch = sum(len(c) for c in channels)
    if values.size != n_frames * n_ch:
        raise ValueError(f"expected {n_frames}x{n_ch} values, found {values.size}")
    return BvhClip(names, parents, np.array(offsets), channels, ft, values.reshape(n_frames, n_ch))


def _rot(axis: str, deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def forward_kinematics(clip: BvhClip) -> np.ndarray:
    """World positions ``(F, N, 3)`` of every node in file units.

    Channel order is the order of the rotation matrices, left to right (first listed is
    outermost), the usual BVH convention.
    """
    F, N = clip.data.shape[0], len(clip.names)
    pos = np.zeros((F, N, 3))
    rot = np.tile(np.eye(3), (F, N, 1, 1))
    col = 0
    for n in range(N):
        local_t = np.tile(clip.offsets[n], (F, 1))
        r = np.tile(np.eye(3), (F, 1, 1))
        for ch in clip.channels[n]:
            v = clip.data[:, col]
            col += 1
            if ch.endswith("position"):
                local_t[:, "XYZ".index(ch[0])] += v
            else:
                r = r @ _rot(ch[0], v)
        p = clip.parents[n]
        if p < 0:
            pos[:, n], rot[:, n] = local_t, r
        else:
            pos[:, n] = pos[:, p] + np.einsum("fij,fj->fi", rot[:, p], local_t)
            rot[:, n] = rot[:, p] @ r
    return pos


def _to_y_up(p: np.ndarray, idx: dict[int, int]) -> np.ndarray:
    """Rotate so the head is above the ankles along +y (handles y-up and z-up exporters)."""
    d = p[:, idx[J["head"]]].mean(0) - 0.5 * (
        p[:, idx[J["l_ankle"]]] + p[:, idx[J["r_ankle"]]]
    ).mean(0)
    axis = int(np.abs(d).argmax())
    if axis == 1:
        return p if d[1] > 0 else p * np.array([1, -1, -1])
    if axis == 2:  # z up: (x, y, z) -> (x, z, -y), a proper rotation
        q = np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)
        return q if d[2] > 0 else q * np.array([1, -1, -1])
    raise ValueError("x-up BVH files are not supported")


def load_bvh(source: str | Path, scale: float | None = None) -> dict[str, np.ndarray | float]:
    """Read BVH text or a ``.bvh`` path into ``joints (T, 24, 3)`` metres, y up, at 30 fps.

    ``scale`` (file units to metres) is guessed from the standing height when omitted. Raises
    ``ValueError`` naming any joint the rig lacks among the mandatory ones.
    """
    text = Path(source).read_text() if "MOTION" not in str(source) else str(source)
    clip = parse_bvh(text)
    pos = forward_kinematics(clip)
    m = bvh_to_skeleton_map(clip.names)
    missing = [k for k in _MANDATORY if J[k] not in m]
    if missing:
        raise ValueError(f"BVH rig lacks mandatory joints: {missing}")
    pos = _to_y_up(pos, m)
    F = pos.shape[0]
    j = np.full((F, N_JOINTS, 3), np.nan)
    for sk, b in m.items():
        j[:, sk] = pos[:, b]
    if scale is None:
        for s in _UNIT_GUESSES:
            h = (j[0, J["head"], 1] - min(j[0, J["l_ankle"], 1], j[0, J["r_ankle"], 1])) * s + 0.24
            if 1.2 <= h <= 2.2:
                scale = s
                break
        if scale is None:
            raise ValueError("cannot guess the BVH unit; pass scale= (file units to metres)")
    j = j * scale
    j[..., 1] -= np.nanmin(j[..., 1])  # feet on the ground
    _fill_optional(j)
    if abs(clip.frame_time * OUT_FPS - 1.0) > 1e-3:
        t_src = np.arange(F) * clip.frame_time
        t_out = np.arange(0, t_src[-1] + 1e-9, 1.0 / OUT_FPS)
        j = np.stack(
            [
                np.stack([np.interp(t_out, t_src, j[:, k, a]) for a in range(3)], -1)
                for k in range(N_JOINTS)
            ],
            axis=1,
        )
    return {"joints": j.astype(np.float32), "fps": float(OUT_FPS), "scale": float(scale)}


def _fill_optional(j: np.ndarray) -> None:
    """Fill joints a rig may not have: collars, extra spine joints, hands and feet."""
    up = np.array([0.0, 1.0, 0.0])
    right = j[:, J["r_hip"]] - j[:, J["l_hip"]]
    fwd = np.cross(up, right)
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-9)
    mid_sh = 0.5 * (j[:, J["l_shoulder"]] + j[:, J["r_shoulder"]])
    for side in ("l", "r"):
        if np.isnan(j[:, J[f"{side}_collar"]]).any():
            j[:, J[f"{side}_collar"]] = mid_sh + 0.5 * (j[:, J[f"{side}_shoulder"]] - mid_sh)
        if np.isnan(j[:, J[f"{side}_hand"]]).any():
            d = j[:, J[f"{side}_wrist"]] - j[:, J[f"{side}_elbow"]]
            d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
            j[:, J[f"{side}_hand"]] = j[:, J[f"{side}_wrist"]] + 0.085 * d
        if np.isnan(j[:, J[f"{side}_foot"]]).any():
            j[:, J[f"{side}_foot"]] = j[:, J[f"{side}_ankle"]] + 0.14 * fwd - 0.07 * up
    pel, top = j[:, J["pelvis"]], mid_sh
    for k, name in enumerate(("spine1", "spine2", "spine3"), start=1):
        if np.isnan(j[:, J[name]]).any():
            j[:, J[name]] = pel + 0.25 * k * (top - pel)
    if np.isnan(j).any():
        raise ValueError("some skeleton joints could not be mapped or derived from this rig")
