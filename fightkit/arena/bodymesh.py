"""Skinned human body for the arena fighters: template build and per-fighter fitting.

The fight engine works on the 24-joint skeleton and never sees this module; it only feeds the
viewer. The body is the MakeHuman base mesh with the skin weights of its default rig, both released
under CC0 (``assets/README.md``). ``python -m fightkit.arena.bodymesh`` reads the files that
``download()`` fetches into ``data/makehuman`` and writes the committed template
``fightkit/arena/assets/body_v1.npz``, so the app runs without the download.

Template (all in the fighter's body frame: x forward, y up, z right, metres, soles on y = 0):

* ``verts``: the body of a neutral young man, plus ``shapes``: additive vertex offsets (muscle,
  weight, proportions, three ethnic variants) that ``fit`` blends per fighter;
* ``points``: every rig joint and landmark, with the same offsets, so joints follow the shape;
* skin weights merged onto the 66 bones of ``RIG`` (at most four per vertex);
* two *shells*, copies of the skin that ``fit`` pushes out along the normals to make clothing:
  legwear from the waist to the ankles (the shader cuts it to trunks, shorts or long trousers) and
  gloves.

``fit`` turns a ``core.skeleton.Body`` and a shape into a ``FittedBody``: the mesh is scaled to
the fighter's stature and its legs, arms and trunk are stretched bone by bone to the engine's
segment lengths, so a fist or a foot drawn on screen is where the engine says it is. Shoulders keep
their anatomical place (the engine's shoulder joint sits about 6 cm higher than a real one), which
is why ``perform`` drives the arms by their wrists and not by copying joints.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.core.config import repo_root
from fightkit.core.log import get_logger
from fightkit.core.skeleton import Body, Segments, rest_offsets
from fightkit.core.skeleton import J as GJ

__all__ = [
    "N_STREAM",
    "RIG",
    "RIG_INDEX",
    "RIG_NAMES",
    "RIG_PARENT",
    "BodyTemplate",
    "FittedBody",
    "Shape",
    "build_template",
    "download",
    "fit",
    "load_template",
    "pack",
    "shape_for",
]

log = get_logger("arena.bodymesh")
ASSET = Path(__file__).parent / "assets" / "body_v1.npz"
MH_DIR = "data/makehuman"
MH_URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
MH_UNIT = 0.1  # MakeHuman lengths are decimetres
GROUPS = ("body", "helper-l-eye", "helper-r-eye")  # base.obj groups that make the visible mesh
LEGWEAR, GLOVE = 1, 2  # shell ids
SIDES = (("l", "L"), ("r", "R"))
FINGERS = ("thumb", "index", "middle", "ring", "pinky")

_ETHNIC = ("caucasian", "asian", "african")
_UNIVERSAL = {
    "muscle": "universal-male-young-maxmuscle-averageweight",
    "lean": "universal-male-young-averagemuscle-minweight",
    "heavy": "universal-male-young-averagemuscle-maxweight",
    "muscle_lean": "universal-male-young-maxmuscle-minweight",
    "muscle_heavy": "universal-male-young-maxmuscle-maxweight",
}
_IDEAL = "proportions/male-young-maxmuscle-averageweight-idealproportions"
SHAPES = (*_ETHNIC, *_UNIVERSAL, "ideal")


# ----------------------------------------------------------------------------- the rig
def _rig() -> list[tuple[str, str | None, list[str]]]:
    """(bone, parent, MakeHuman bones it takes weights from); streamed bones first, fingers last."""
    rig: list[tuple[str, str | None, list[str]]] = [
        ("pelvis", None, ["root", "pelvis.L", "pelvis.R"]),
        ("spine1", "pelvis", ["spine05"]),
        ("spine2", "spine1", ["spine04"]),
        ("spine3", "spine2", ["spine03"]),
        ("spine4", "spine3", ["spine02"]),
        ("chest", "spine4", ["spine01", "breast.L", "breast.R"]),
        ("neck1", "chest", ["neck01"]),
        ("neck2", "neck1", ["neck02"]),
        ("neck3", "neck2", ["neck03"]),
        ("head", "neck3", ["head"]),
    ]
    for s, m in SIDES:
        palm = [f"wrist.{m}", *(f"metacarpal{k}.{m}" for k in (1, 2, 3, 4))]
        rig += [
            (f"{s}_clavicle", "chest", [f"clavicle.{m}"]),
            (f"{s}_shoulder", f"{s}_clavicle", [f"shoulder01.{m}"]),
            (f"{s}_upperarm1", f"{s}_shoulder", [f"upperarm01.{m}"]),
            (f"{s}_upperarm2", f"{s}_upperarm1", [f"upperarm02.{m}"]),
            (f"{s}_forearm1", f"{s}_upperarm2", [f"lowerarm01.{m}"]),
            (f"{s}_forearm2", f"{s}_forearm1", [f"lowerarm02.{m}"]),
            (f"{s}_hand", f"{s}_forearm2", palm),
            (f"{s}_thigh1", "pelvis", [f"upperleg01.{m}"]),
            (f"{s}_thigh2", f"{s}_thigh1", [f"upperleg02.{m}"]),
            (f"{s}_shin1", f"{s}_thigh2", [f"lowerleg01.{m}"]),
            (f"{s}_shin2", f"{s}_shin1", [f"lowerleg02.{m}"]),
            (f"{s}_foot", f"{s}_shin2", [f"foot.{m}"]),
            (f"{s}_toes", f"{s}_foot", [f"toe{a}-{b}.{m}" for a in range(1, 6) for b in (1, 2, 3)]),
        ]  # fmt: skip
    for s, m in SIDES:
        for f, name in enumerate(FINGERS, 1):
            for k in (1, 2, 3):
                parent = f"{s}_hand" if k == 1 else f"{s}_{name}{k - 1}"
                rig.append((f"{s}_{name}{k}", parent, [f"finger{f}-{k}.{m}"]))
    return rig


RIG = _rig()
RIG_NAMES = tuple(n for n, _, _ in RIG)
RIG_INDEX = {n: i for i, n in enumerate(RIG_NAMES)}
RIG_PARENT = tuple(-1 if p is None else RIG_INDEX[p] for _, p, _ in RIG)
N_STREAM = RIG_INDEX["l_thumb1"]  # bones [0, N_STREAM) are streamed; the viewer poses the fingers


def _points() -> dict[str, list[tuple[str, str]]]:
    """Landmark -> MakeHuman (bone, end) list, averaged. Every rig bone's head is a landmark."""
    pts: dict[str, list[tuple[str, str]]] = {}
    for name, _, mh in RIG:
        pts[name] = [(mh[0], "head")]
    pts["pelvis"] = [("upperleg01.L", "head"), ("upperleg01.R", "head")]  # mid hips; lifted in fit
    pts["head_top"] = [("head", "tail")]
    for s, m in SIDES:
        pts[f"{s}_toes"] = [(f"toe{a}-1.{m}", "head") for a in range(1, 6)]
        pts[f"{s}_toe_tip"] = [(f"toe{a}-{3 if a > 1 else 2}.{m}", "tail") for a in range(1, 4)]
        pts[f"{s}_eye"] = [(f"eye.{m}", "head")]
        pts[f"{s}_eye_front"] = [(f"eye.{m}", "tail")]
        for f, name in enumerate(FINGERS, 1):
            pts[f"{s}_{name}_tip"] = [(f"finger{f}-3.{m}", "tail")]
    return pts


POINTS = _points()
POINT_NAMES = tuple(POINTS)
POINT_INDEX = {n: i for i, n in enumerate(POINT_NAMES)}
# landmarks that are not bone heads move with this bone
_POINT_BONE = {"head_top": "head"}
for _s, _ in SIDES:
    _POINT_BONE |= {f"{_s}_toe_tip": f"{_s}_toes", f"{_s}_eye": "head", f"{_s}_eye_front": "head"}
    _POINT_BONE |= {f"{_s}_{_f}_tip": f"{_s}_{_f}3" for _f in FINGERS}


# ----------------------------------------------------------------------------- MakeHuman files
def download(dest: Path | None = None) -> Path:
    """Fetch the CC0 MakeHuman files the template is built from (about 6 MB) into ``data/``."""
    import urllib.request

    dest = dest or repo_root() / MH_DIR
    (dest / "targets").mkdir(parents=True, exist_ok=True)
    files = {
        "base.obj": "3dobjs/base.obj",
        "default.mhskel": "rigs/default.mhskel",
        "default_weights.mhw": "rigs/default_weights.mhw",
    }
    macro = "targets/macrodetails/"
    for e in _ETHNIC:
        files[f"targets/{e}-male-young.target"] = f"{macro}{e}-male-young.target"
    for t in _UNIVERSAL.values():
        files[f"targets/{t}.target"] = f"{macro}{t}.target"
    files[f"targets/{_IDEAL.split('/')[1]}.target"] = f"{macro}{_IDEAL}.target"
    for local, remote in files.items():
        out = dest / local
        if not out.exists():
            log.info("downloading %s", remote)
            urllib.request.urlretrieve(MH_URL + remote, out)  # noqa: S310  (fixed https host)
    return dest


def _to_body_frame(v: np.ndarray) -> np.ndarray:
    """MakeHuman axes (x left, y up, z forward, decimetres) -> body frame (x fwd, y up, z right)."""
    return np.stack([v[..., 2], v[..., 1], -v[..., 0]], -1) * MH_UNIT


def _read_obj(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """All vertices and the quads of every group in ``GROUPS``."""
    verts: list[list[float]] = []
    quads: dict[str, list[list[int]]] = {g: [] for g in GROUPS}
    group = ""
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group in quads:
            quads[group].append([int(p.split("/")[0]) - 1 for p in line.split()[1:]])
    return np.array(verts), {g: np.array(q) for g, q in quads.items()}


def _read_target(path: Path, n: int) -> np.ndarray:
    d = np.zeros((n, 3))
    for line in path.read_text().splitlines():
        if line and line[0] != "#":
            p = line.split()
            d[int(p[0])] = [float(x) for x in p[1:4]]
    return d


# ----------------------------------------------------------------------------- template
@dataclass
class BodyTemplate:
    verts: np.ndarray  # (V, 3)
    shapes: np.ndarray  # (K, V, 3) offsets, order SHAPES
    points: np.ndarray  # (P, 3) landmarks, order POINT_NAMES
    point_shapes: np.ndarray  # (K, P, 3)
    tris: np.ndarray  # (F, 3) int32
    skin_index: np.ndarray  # (V, 4) uint8 rig bone
    skin_weight: np.ndarray  # (V, 4) float32, rows sum to 1
    eye: np.ndarray  # (V,) bool: vertex of an eyeball
    shell: np.ndarray  # (V,) uint8: 0 skin, LEGWEAR or GLOVE for a clothing-shell vertex
    shell_src: np.ndarray  # (V,) int32: the skin vertex a shell vertex copies (-1 for skin)
    shell_v: np.ndarray  # (V,) legwear height coordinate, 0 at the ankle .. 1 at the waistband
    n_skin_tris: int  # triangles [0, n_skin_tris) are skin, the rest shells

    def save(self, path: Path = ASSET) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            verts=self.verts.astype(np.float32),
            shapes=self.shapes.astype(np.float16),
            points=self.points.astype(np.float32),
            point_shapes=self.point_shapes.astype(np.float32),
            tris=self.tris.astype(np.uint16),
            skin_index=self.skin_index.astype(np.uint8),
            skin_weight=np.round(self.skin_weight * 255).astype(np.uint8),
            eye=self.eye,
            shell=self.shell,
            shell_src=self.shell_src.astype(np.int32),
            shell_v=self.shell_v.astype(np.float32),
            n_skin_tris=np.int64(self.n_skin_tris),
            rig=np.array(RIG_NAMES),
            point_names=np.array(POINT_NAMES),
            shape_names=np.array(SHAPES),
        )


@lru_cache(maxsize=1)
def load_template(path: Path = ASSET) -> BodyTemplate:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m fightkit.arena.bodymesh")
    z = np.load(path)
    if tuple(z["rig"]) != RIG_NAMES or tuple(z["point_names"]) != POINT_NAMES:
        raise ValueError(f"{path} was built for another rig: rebuild it")
    w = z["skin_weight"].astype(np.float64)
    return BodyTemplate(
        z["verts"].astype(np.float64),
        z["shapes"].astype(np.float64),
        z["points"].astype(np.float64),
        z["point_shapes"].astype(np.float64),
        z["tris"].astype(np.int32),
        z["skin_index"],
        w / w.sum(1, keepdims=True),
        z["eye"],
        z["shell"],
        z["shell_src"],
        z["shell_v"].astype(np.float64),
        int(z["n_skin_tris"]),
    )


def build_template(src: Path | None = None) -> BodyTemplate:
    """Read the MakeHuman files and assemble the template (see the module docstring)."""
    src = src or repo_root() / MH_DIR
    raw, groups = _read_obj(src / "base.obj")
    n = len(raw)
    quads = np.concatenate([groups[g] for g in GROUPS])
    keep = np.unique(quads)  # vertices of the visible mesh; joint cubes and other helpers go
    remap = np.full(n, -1)
    remap[keep] = np.arange(len(keep))
    quads = remap[quads]
    eye = np.isin(keep, np.unique(np.concatenate([groups[g] for g in GROUPS[1:]])))
    tg = src / "targets"
    ethnic = [_read_target(tg / f"{e}-male-young.target", n) for e in _ETHNIC]
    mean_e = sum(ethnic) / len(ethnic)
    shapes = [e - mean_e for e in ethnic]
    shapes += [_read_target(tg / f"{t}.target", n) for t in _UNIVERSAL.values()]
    shapes.append(_read_target(tg / f"{_IDEAL.split('/')[1]}.target", n))
    base = raw + mean_e

    sk = json.loads((src / "default.mhskel").read_text())
    bones, joints = sk["bones"], sk["joints"]
    avg = np.zeros((len(POINT_NAMES), n))  # landmark = mean of joint-cube vertices: linear in shape
    for i, name in enumerate(POINT_NAMES):
        for bone, end in POINTS[name]:
            idx = joints[bones[bone][end]]
            avg[i, idx] += 1.0 / (len(idx) * len(POINTS[name]))
    f = _to_body_frame
    verts, points = f(base[keep]), f(avg @ base)  # the floor is found in fit
    v_sh = np.stack([f(s[keep]) for s in shapes])
    p_sh = np.stack([f(avg @ s) for s in shapes])

    # weights: every MakeHuman bone gives its weights to the rig bone that lists it, or to the rig
    # bone of its nearest listed ancestor (face and tongue bones end up on the head)
    owner = {m: RIG_INDEX[name] for name, _, mhs in RIG for m in mhs}
    for b in bones:
        a = b
        while a not in owner:
            a = bones[a]["parent"]
        owner.setdefault(b, owner[a])
    dense = np.zeros((len(keep), len(RIG)))
    for b, lst in json.loads((src / "default_weights.mhw").read_text())["weights"].items():
        for i, x in lst:
            if remap[i] >= 0:
                dense[remap[i], owner[b]] += x
    dense[eye] = 0.0
    dense[eye, RIG_INDEX["head"]] = 1.0  # eyeballs are rigid in the skull
    top = np.argsort(-dense, axis=1)[:, :4]
    w = np.take_along_axis(dense, top, 1)
    if (w.sum(1) <= 0).any():
        raise ValueError("unweighted body vertices in the MakeHuman weight file")
    w = w / w.sum(1, keepdims=True)

    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    a, b, c = (verts[tris[:, k]] for k in range(3))
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:  # keep outward winding
        tris = tris[:, ::-1]
    # clothing shells: copies of the skin of the legs and hips, and of the hands and wrists
    P = {nm: points[i] for nm, i in POINT_INDEX.items()}

    def share(*parts: str) -> np.ndarray:
        cols = [i for i, nm in enumerate(RIG_NAMES) if nm.split("_", 1)[-1].startswith(parts)]
        return dense[:, cols].sum(1) / np.maximum(dense.sum(1), 1e-9)

    y = verts[:, 1]
    ankle_y, waist_y = P["l_foot"][1] + 0.035, P["spine2"][1] + 0.03
    legs = (
        (share("pelvis", "spine1", "spine2", "thigh", "shin") > 0.5) & (y > ankle_y) & (y < waist_y)
    )
    near_wrist = np.minimum(
        np.linalg.norm(verts - P["l_hand"], axis=1), np.linalg.norm(verts - P["r_hand"], axis=1)
    )
    hands = (share("hand", *FINGERS) > 0.5) | ((share("forearm2") > 0.5) & (near_wrist < 0.055))
    n_skin = len(tris)
    shell = np.zeros(len(verts), np.uint8)
    shell_src = np.full(len(verts), -1, np.int32)
    shell_v = np.zeros(len(verts))
    for region, sel in ((LEGWEAR, legs & ~eye), (GLOVE, hands)):
        skin = tris[:n_skin]
        faces = skin[sel[skin].all(1)]
        src = np.unique(faces)
        new = np.full(len(verts), -1)
        new[src] = len(verts) + np.arange(len(src))
        verts = np.concatenate([verts, verts[src]])
        v_sh = np.concatenate([v_sh, v_sh[:, src]], 1)
        top, w = np.concatenate([top, top[src]]), np.concatenate([w, w[src]])
        eye = np.concatenate([eye, np.zeros(len(src), bool)])
        shell = np.concatenate([shell, np.full(len(src), region, np.uint8)])
        shell_src = np.concatenate([shell_src, src.astype(np.int32)])
        v_new = (
            (y[src] - ankle_y) / (waist_y - ankle_y) if region == LEGWEAR else np.zeros(len(src))
        )
        shell_v = np.concatenate([shell_v, v_new])
        tris = np.concatenate([tris, new[faces]])
    return BodyTemplate(
        verts, v_sh, points, p_sh, tris.astype(np.int32), top.astype(np.uint8), w, eye,
        shell, shell_src, shell_v, n_skin,
    )  # fmt: skip


# ----------------------------------------------------------------------------- shape
@dataclass(frozen=True)
class Shape:
    """Physique sliders in MakeHuman's sense: 0.5 is average, 1 the extreme.

    ``ethnic`` weights the three face/body variants and is normalised; ``girth`` scales limb and
    trunk thickness after the fit.
    """

    muscle: float = 0.85
    weight: float = 0.5
    ideal: float = 0.6
    ethnic: tuple[float, float, float] = (1.0, 1.0, 1.0)
    girth: float = 1.0

    def coefficients(self) -> np.ndarray:
        """Blend weight of every entry of ``SHAPES`` (MakeHuman's bilinear muscle/weight rule)."""
        e = np.asarray(self.ethnic, dtype=np.float64)
        e = e / max(e.sum(), 1e-9)
        m_max = float(np.clip(2 * self.muscle - 1, 0, 1))
        w_min = float(np.clip(1 - 2 * self.weight, 0, 1))
        w_max = float(np.clip(2 * self.weight - 1, 0, 1))
        w_avg = 1 - w_min - w_max
        uni = dict(
            muscle=m_max * w_avg, lean=(1 - m_max) * w_min, heavy=(1 - m_max) * w_max,
            muscle_lean=m_max * w_min, muscle_heavy=m_max * w_max,
        )  # fmt: skip
        return np.array([*e, *(uni[k] for k in _UNIVERSAL), float(np.clip(self.ideal, 0, 1))])


def shape_for(body: Body, look: dict[str, Any] | None = None) -> Shape:
    """Default physique from a fighter's ``build`` (0.85 lean .. 1.2 heavy); a look overrides it."""
    b = float(np.clip((body.build - 0.85) / 0.35, 0, 1))
    d = dict(muscle=0.78 + 0.22 * b, weight=0.32 + 0.4 * b, girth=0.97 + 0.08 * b)
    d.update((look or {}).get("shape", {}))
    if "ethnic" in d:
        d["ethnic"] = tuple(float(x) for x in d["ethnic"])
    return Shape(**d)


# ----------------------------------------------------------------------------- fit
@dataclass
class FittedBody:
    """A fighter's mesh and rig bind pose (body frame, soles on y = 0, pelvis over the origin)."""

    body: Body
    verts: np.ndarray  # (V, 3) float32
    joints: np.ndarray  # (B, 3) bind position of every rig bone's head
    points: dict[str, np.ndarray]  # landmarks in the bind pose (eyes, ball of foot, fist, ...)
    finger_axis: np.ndarray  # (B, 3) finger curl axis in the bind pose, length = full-fist angle
    masks: np.ndarray  # (V, 4) uint8: hand, foot, eye, shell (0 skin, 127 legwear, 254 glove)
    coord: np.ndarray  # (V, 2) uint8: legwear height (0 ankle .. 255 waistband) of a shell
    # vertex; for skin, the height of its legwear copy (255 above the waist, 0 below the ankle)
    template: BodyTemplate = field(repr=False)

    def joint(self, name: str) -> np.ndarray:
        return self.joints[RIG_INDEX[name]]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _stretch(d: np.ndarray, along: float, across: float) -> np.ndarray:
    """Linear map scaling by ``along`` on the unit axis ``d`` and by ``across`` around it."""
    return across * np.eye(3) + (along - across) * np.outer(d, d)


def fit(
    body: Body,
    shape: Shape | None = None,
    template: BodyTemplate | None = None,
    wear: dict[str, float] | None = None,
) -> FittedBody:
    """Blend the physique, scale to the fighter's stature and stretch every segment to the engine's
    bone lengths (legs and arms exactly; the trunk so the neck base sits at the engine's).

    ``wear``: how far (m) each clothing shell stands off the skin: ``legwear`` (default 0.006;
    more reads as looser cloth) and ``glove`` (default 0.010).
    """
    tp = template or load_template()
    wear = {"legwear": 0.006, "glove": 0.010, **(wear or {})}
    shape = shape or shape_for(body)
    c = shape.coefficients()
    v = tp.verts + np.tensordot(c, tp.shapes, 1)
    p = tp.points + np.tensordot(c, tp.point_shapes, 1)
    k = body.height / float(np.ptp(v[:, 1]))
    v, p = v * k, p * k
    P = {n: p[i] for n, i in POINT_INDEX.items()}
    seg, off, s, g = Segments.of(body), rest_offsets(body), body.scale, shape.girth

    hips_mid = P["pelvis"].copy()
    P["pelvis"] = hips_mid + np.array([0.0, 0.07 * s, 0.0])
    # per bone: bind head h, fitted head h2 and the linear map A applied around the head
    A = np.tile(np.eye(3), (len(RIG), 1, 1))
    h = np.stack([P[n] for n in RIG_NAMES])
    h2 = h.copy()
    neck_rise = (off[GJ["spine1"]] + off[GJ["spine2"]] + off[GJ["spine3"]] + off[GJ["neck"]])[1]
    k_trunk = neck_rise / (P["neck1"][1] - P["pelvis"][1])
    for n in ("pelvis", "spine1", "spine2", "spine3", "spine4", "chest"):
        A[RIG_INDEX[n]] = np.diag([g, 1.0 if n == "pelvis" else k_trunk, g])
    for side in ("l", "r"):
        sh, el, wr = P[f"{side}_upperarm1"], P[f"{side}_forearm1"], P[f"{side}_hand"]
        hp, kn, an = P[f"{side}_thigh1"], P[f"{side}_shin1"], P[f"{side}_foot"]
        for names, a, b, length in (
            (("upperarm1", "upperarm2"), sh, el, seg.upper_arm),
            (("forearm1", "forearm2"), el, wr, seg.forearm),
            (("thigh1", "thigh2"), hp, kn, seg.thigh),
            (("shin1", "shin2"), kn, an, seg.shin),
        ):
            for nm in names:
                A[RIG_INDEX[f"{side}_{nm}"]] = _stretch(
                    _unit(b - a), length / float(np.linalg.norm(b - a)), g
                )
    for i in range(1, len(RIG)):  # heads follow their parent's map (parents precede children)
        par = RIG_PARENT[i]
        h2[i] = h2[par] + A[par] @ (h[i] - h[par])
    for side in ("l", "r"):  # the twist bone of a limb segment starts on the segment's own line
        for a, mid, b in (("upperarm1", "upperarm2", "forearm1"), ("forearm1", "forearm2", "hand"),
                          ("thigh1", "thigh2", "shin1"), ("shin1", "shin2", "foot")):  # fmt: skip
            ia, im, ib = (RIG_INDEX[f"{side}_{x}"] for x in (a, mid, b))
            d = _unit(h2[ib] - h2[ia])
            h2[im] = h2[ia] + d * float((h2[im] - h2[ia]) @ d)
    for side in ("l", "r"):  # hips sit where the engine puts them; the legs hang from there
        i = RIG_INDEX[f"{side}_thigh1"]
        shift = (h2[0] + off[GJ[f"{side}_hip"]]) - h2[i]
        for j in range(len(RIG)):
            a = j
            while a not in (-1, i):
                a = RIG_PARENT[a]
            if a == i:
                h2[j] += shift

    w, idx = tp.skin_weight, tp.skin_index
    out = np.zeros_like(v)
    for kk in range(4):
        b = idx[:, kk]
        out += w[:, kk : kk + 1] * (h2[b] + np.einsum("vij,vj->vi", A[b], v - h[b]))
    pts = {}
    for name, bone in _POINT_BONE.items():
        b = RIG_INDEX[bone]
        pts[name] = h2[b] + A[b] @ (P[name] - h[b])

    # clothing: shell vertices stand off the skin along its normals
    normals = _vertex_normals(out, tp.tris[: tp.n_skin_tris])
    is_shell = tp.shell > 0
    gap = np.where(tp.shell == LEGWEAR, wear["legwear"], wear["glove"])[is_shell]
    src = tp.shell_src[is_shell]
    out[is_shell] = out[src] + normals[src] * gap[:, None] * s

    # put the soles on the floor and the pelvis over the origin
    lift = np.array([h2[0, 0], float(out[~is_shell, 1].min()), h2[0, 2]])
    out, h2 = out - lift, h2 - lift
    pts = {n: q - lift for n, q in pts.items()}
    for side in ("l", "r"):
        ankle, toes = h2[RIG_INDEX[f"{side}_foot"]], h2[RIG_INDEX[f"{side}_toes"]]
        fwd = _unit((toes - ankle) * np.array([1.0, 0.0, 1.0]))
        pts[f"{side}_foot_fwd"] = fwd  # unit direction the foot points in the bind pose
        pts[f"{side}_ball"] = np.array([ankle[0], 0.0, ankle[2]]) + seg.toe_fwd * fwd
        kn = h2[RIG_INDEX[f"{side}_middle1"]]
        pts[f"{side}_fist"] = h2[RIG_INDEX[f"{side}_hand"]] + 0.75 * (
            kn - h2[RIG_INDEX[f"{side}_hand"]]
        )
    pts["head_anchor"] = h2[RIG_INDEX["neck1"]] + off[GJ["head"]]

    return FittedBody(
        body,
        out.astype(np.float32),
        h2,
        pts,
        _finger_axes(h2, pts),
        *_masks(tp),
        tp,
    )


def _vertex_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted unit normals of the vertices used by ``tris`` (zero elsewhere)."""
    a, b, c = (v[tris[:, k]] for k in range(3))
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# closing angles (rad) of a full fist per finger joint: knuckle, middle, tip
_CURL = {"thumb": (0.55, 0.45, 0.95), "index": (1.3, 1.6, 1.0), "middle": (1.35, 1.6, 1.0),
         "ring": (1.4, 1.6, 1.0), "pinky": (1.45, 1.55, 1.0)}  # fmt: skip


def _finger_axes(h: np.ndarray, pts: dict[str, np.ndarray]) -> np.ndarray:
    """Curl axis of every finger bone in the bind pose, scaled by its full-fist angle.

    A finger curls in the plane it lies in (wrist, middle joint, tip): the axis is that plane's
    normal, signed so that a positive rotation closes the hand. The thumb's first bone swings
    across the palm about the direction of the fingers; its other two fold toward the little finger.
    """
    ax = np.zeros((len(RIG), 3))
    for s in ("l", "r"):
        wrist = h[RIG_INDEX[f"{s}_hand"]]
        along = _unit(h[RIG_INDEX[f"{s}_middle1"]] - wrist)
        radial = _unit(h[RIG_INDEX[f"{s}_index1"]] - h[RIG_INDEX[f"{s}_pinky1"]])
        palm = _unit(np.cross(along, radial) * (1.0 if s == "l" else -1.0))  # out of the palm
        pts[f"{s}_palm"] = palm
        for f in FINGERS:
            bones = [RIG_INDEX[f"{s}_{f}{k}"] for k in (1, 2, 3)]
            tip = pts[f"{s}_{f}_tip"]
            for k, b in enumerate(bones):
                arm = tip - h[b]
                if f == "thumb":
                    n, toward = (along, palm) if k == 0 else (palm, -radial)
                else:
                    n = np.cross(h[bones[1]] - wrist, tip - wrist)
                    n, toward = (_unit(n) if np.linalg.norm(n) > 1e-9 else radial), palm
                if np.cross(n, arm) @ toward < 0:  # +angle must move the tip that way
                    n = -n
                ax[b] = n * _CURL[f][k]
    return ax


def _masks(tp: BodyTemplate) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex part masks and coordinates for the shader (see ``FittedBody``)."""
    dense = np.zeros((len(tp.verts), len(RIG)))
    np.put_along_axis(dense, tp.skin_index.astype(np.int64), tp.skin_weight, 1)

    def of(*prefixes: str) -> np.ndarray:
        cols = [i for i, n in enumerate(RIG_NAMES) if n.split("_", 1)[-1].startswith(prefixes)]
        return dense[:, cols].sum(1)

    parts = np.stack([of("hand", *FINGERS), of("foot", "toes"), tp.eye.astype(float)], 1)
    masks = np.concatenate([np.round(255 * np.clip(parts, 0, 1)), tp.shell[:, None] * 127.0], 1)
    # skin that has a legwear copy carries that copy's height, so the shader can paint the skin a
    # garment covers in the garment's colour (where the body folds, skin pokes through the shell
    # and shell triangles turn inside out). Skin above the waist reads 1, skin below the ankle 0.
    under = np.where(of("foot", "toes", "shin") > 0.5, 0.0, 1.0)
    leg = tp.shell == LEGWEAR
    # capped below 1, which means "above the waist": the skin just under the waistband is covered
    # too, and at uint8 precision its own height would read as bare skin
    under[tp.shell_src[leg]] = np.minimum(tp.shell_v[leg], 0.97)
    coord = np.stack([tp.shell_v, np.where(tp.shell > 0, 0.0, under)], 1)
    coord = np.round(255 * np.clip(coord, 0, 1))
    return masks.astype(np.uint8), coord.astype(np.uint8)


# ----------------------------------------------------------------------------- viewer payload
def pack(header: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    """One binary blob for the viewer: uint32 header length, JSON header, then raw arrays.

    The header lists every array's dtype, shape and byte offset (4-byte aligned, little endian).
    """
    blobs, table, pos = [], {}, 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        raw = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        table[name] = dict(dtype=a.dtype.name, shape=list(a.shape), offset=pos)
        pad = (-len(raw)) % 4
        blobs.append(raw + b"\0" * pad)
        pos += len(raw) + pad
    head = json.dumps({**header, "arrays": table}).encode("utf-8")
    head += b" " * ((-len(head) - 4) % 4)
    return struct.pack("<I", len(head)) + head + b"".join(blobs)


def topology_payload(tp: BodyTemplate | None = None) -> bytes:
    """What every fighter shares: triangles, skin weights, the rig."""
    tp = tp or load_template()
    header = dict(rig=list(RIG_NAMES), parent=list(RIG_PARENT), n_stream=N_STREAM)
    return pack(
        header,
        dict(
            index=tp.tris.astype(np.uint16).ravel(),
            skin_index=tp.skin_index.astype(np.uint8),
            skin_weight=tp.skin_weight.astype(np.float32),
        ),
    )


def body_payload(fb: FittedBody, attire: dict[str, Any] | None = None) -> bytes:
    """One fighter's vertices, masks, bind joints, finger axes, landmarks and attire hints."""
    header = dict(
        points={n: [round(float(x), 5) for x in q] for n, q in fb.points.items()},
        attire=attire or {},
    )
    return pack(
        header,
        dict(
            position=fb.verts.astype(np.float32),
            mask=fb.masks,
            coord=fb.coord,
            joints=fb.joints.astype(np.float32),
            finger_axis=fb.finger_axis.astype(np.float32),
        ),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src", default=None, help="folder with the MakeHuman files (default: download)"
    )
    a = ap.parse_args(argv)
    src = Path(a.src) if a.src else download()
    tp = build_template(src)
    tp.save()
    load_template.cache_clear()
    fb = fit(Body(height=1.72))
    log.info(
        "wrote %s (%.0f KB): %d vertices (%d in clothing shells), %d triangles, %d bones; "
        "reference fit %.3f m tall",
        ASSET, ASSET.stat().st_size / 1024, len(tp.verts), int((tp.shell > 0).sum()), len(tp.tris),
        len(RIG), float(fb.verts[:, 1].max()),
    )  # fmt: skip


if __name__ == "__main__":
    main()
