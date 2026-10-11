"""CMU Graphics Lab motion capture (ASF skeleton + AMC motion) to the 24-joint skeleton.

The CMU database (http://mocap.cs.cmu.edu) is free for any use; files are downloaded into
``data/mocap/cmu/`` (git-ignored). ASF bones carry a direction, a length and a local axis; AMC
frames give per-bone Euler angles. Forward kinematics follows the ASF convention
``M_bone = M_parent C R(dof) C^-1`` with ``R = Rz Ry Rx`` for axis order ``XYZ``; a bone's
position is the *end* of the bone. The result is y up (CMU is already y up), metres, 30 fps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fightkit.core.config import data_path
from fightkit.core.skeleton import N_JOINTS, J

__all__ = ["CMU_DIR", "Asf", "amc_to_skeleton", "load_trial", "parse_amc", "parse_asf"]

CMU_DIR = data_path("data/mocap/cmu")
SRC_FPS = 120
OUT_FPS = 30
INCH = 0.0254


@dataclass
class _Bone:
    name: str
    direction: np.ndarray
    length: float
    axis: np.ndarray  # degrees, order XYZ
    dof: list[str] = field(default_factory=list)


@dataclass
class Asf:
    """Parsed skeleton: bones by name, parent of each bone, root orientation/order."""

    bones: dict[str, _Bone]
    parent: dict[str, str]
    length_unit: float  # file length units per inch (CMU uses 0.45)
    root_order: list[str]
    root_axis: np.ndarray

    @property
    def order(self) -> list[str]:
        """Bones in parent-before-child order (excluding the root)."""
        out, todo = [], ["root"]
        children: dict[str, list[str]] = {}
        for c, p in self.parent.items():
            children.setdefault(p, []).append(c)
        while todo:
            n = todo.pop(0)
            for c in children.get(n, []):
                out.append(c)
                todo.append(c)
        return out


def _euler_xyz(deg: np.ndarray) -> np.ndarray:
    """``(..., 3)`` degrees (x, y, z) -> ``R = Rz @ Ry @ Rx``, shape ``(..., 3, 3)``."""
    a = np.radians(deg)
    cx, cy, cz = np.cos(a[..., 0]), np.cos(a[..., 1]), np.cos(a[..., 2])
    sx, sy, sz = np.sin(a[..., 0]), np.sin(a[..., 1]), np.sin(a[..., 2])
    o, z = np.ones_like(cx), np.zeros_like(cx)
    rx = np.stack(
        [np.stack([o, z, z], -1), np.stack([z, cx, -sx], -1), np.stack([z, sx, cx], -1)], -2
    )
    ry = np.stack(
        [np.stack([cy, z, sy], -1), np.stack([z, o, z], -1), np.stack([-sy, z, cy], -1)], -2
    )
    rz = np.stack(
        [np.stack([cz, -sz, z], -1), np.stack([sz, cz, z], -1), np.stack([z, z, o], -1)], -2
    )
    return rz @ ry @ rx


def parse_asf(path: str | Path) -> Asf:
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    bones: dict[str, _Bone] = {}
    parent: dict[str, str] = {}
    unit = 1.0
    root_order: list[str] = []
    root_axis = np.zeros(3)
    section = ""
    cur: dict | None = None
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith(":"):
            section = ln.split()[0]
            continue
        tok = ln.split()
        if section == ":units" and tok[0] == "length":
            unit = float(tok[1])
        elif section == ":root":
            if tok[0] == "order":
                root_order = [t.lower() for t in tok[1:]]
            elif tok[0] == "orientation":
                root_axis = np.array([float(x) for x in tok[1:4]])
        elif section == ":bonedata":
            if tok[0] == "begin":
                cur = {}
            elif tok[0] == "end" and cur is not None:
                direction = np.array(cur["direction"], dtype=np.float64)
                bones[cur["name"]] = _Bone(
                    cur["name"],
                    direction / max(float(np.linalg.norm(direction)), 1e-12),
                    cur["length"],
                    np.array(cur.get("axis", [0.0, 0.0, 0.0])),
                    cur.get("dof", []),
                )
                cur = None
            elif cur is not None:
                if tok[0] == "name":
                    cur["name"] = tok[1]
                elif tok[0] == "direction":
                    cur["direction"] = [float(x) for x in tok[1:4]]
                elif tok[0] == "length":
                    cur["length"] = float(tok[1])
                elif tok[0] == "axis":
                    cur["axis"] = [float(x) for x in tok[1:4]]
                elif tok[0] == "dof":
                    cur["dof"] = [t.lower() for t in tok[1:]]
        elif section == ":hierarchy":
            if tok[0] in ("begin", "end"):
                continue
            for c in tok[1:]:
                parent[c] = tok[0]
    return Asf(bones, parent, unit, root_order, root_axis)


def parse_amc(path: str | Path) -> dict[str, np.ndarray]:
    """``{bone: (F, n_dof)}`` values in file order; the root has 6 (tx ty tz rx ry rz)."""
    frames: list[dict[str, list[float]]] = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith(":"):
            continue
        tok = ln.split()
        if len(tok) == 1 and tok[0].isdigit():
            frames.append({})
            continue
        if frames:
            frames[-1][tok[0]] = [float(x) for x in tok[1:]]
    names = frames[0].keys()
    return {n: np.array([f[n] for f in frames]) for n in names}


def forward_kinematics(asf: Asf, amc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """End position ``(F, 3)`` of every bone (and the root), in file units."""
    F = len(amc["root"])
    root = amc["root"]
    order = asf.root_order or ["tx", "ty", "tz", "rx", "ry", "rz"]
    t = np.stack([root[:, order.index(a)] for a in ("tx", "ty", "tz")], -1)
    r = np.stack([root[:, order.index(a)] for a in ("rx", "ry", "rz")], -1)
    c_root = _euler_xyz(asf.root_axis)
    mat = {"root": c_root @ _euler_xyz(r) @ c_root.T}
    pos = {"root": t}
    for name in asf.order:
        b = asf.bones[name]
        p = asf.parent[name]
        c = _euler_xyz(b.axis)
        rot = np.zeros((F, 3))
        if name in amc:
            for k, d in enumerate(b.dof):
                rot[:, "xyz".index(d[1])] = amc[name][:, k]
        mat[name] = mat[p] @ c @ _euler_xyz(rot) @ c.T
        pos[name] = pos[p] + b.length * np.einsum("fij,j->fi", mat[name], b.direction)
    return pos


def amc_to_skeleton(pos: dict[str, np.ndarray], unit: float) -> np.ndarray:
    """CMU bone-end positions -> ``(F, 24, 3)`` metres, y up, feet on the ground."""
    s = INCH / unit
    F = len(pos["root"])
    j = np.zeros((F, N_JOINTS, 3))
    j[:, J["pelvis"]] = pos["root"]
    j[:, J["spine1"]] = pos["lowerback"]
    j[:, J["spine2"]] = pos["upperback"]
    j[:, J["spine3"]] = pos["thorax"]
    j[:, J["neck"]] = pos["lowerneck"]
    j[:, J["head"]] = 0.5 * (pos["upperneck"] + pos["head"])
    for side in ("l", "r"):
        j[:, J[f"{side}_hip"]] = pos[f"{side}hipjoint"]
        j[:, J[f"{side}_knee"]] = pos[f"{side}femur"]
        j[:, J[f"{side}_ankle"]] = pos[f"{side}tibia"]
        j[:, J[f"{side}_foot"]] = pos[f"{side}foot"]
        j[:, J[f"{side}_collar"]] = 0.5 * (pos["thorax"] + pos[f"{side}clavicle"])
        j[:, J[f"{side}_shoulder"]] = pos[f"{side}clavicle"]
        j[:, J[f"{side}_elbow"]] = pos[f"{side}humerus"]
        j[:, J[f"{side}_wrist"]] = pos[f"{side}radius"]
        j[:, J[f"{side}_hand"]] = pos[f"{side}hand"]
    j = j * s
    j[..., 1] -= np.percentile(j[:, [J["l_foot"], J["r_foot"]], 1], 1)
    return j


def _resample(j: np.ndarray, src: float, dst: float) -> np.ndarray:
    t_src = np.arange(len(j)) / src
    t_out = np.arange(0, t_src[-1] + 1e-9, 1.0 / dst)
    flat = j.reshape(len(j), -1)
    out = np.stack([np.interp(t_out, t_src, flat[:, k]) for k in range(flat.shape[1])], -1)
    return out.reshape((len(t_out),) + j.shape[1:])


def download(trials: list[str], root: str | Path | None = None) -> list[Path]:
    """Fetch the ASF and AMC files of ``trials`` (e.g. ``"135_04"``) from the CMU site."""
    import urllib.request

    d = Path(root) if root else CMU_DIR
    d.mkdir(parents=True, exist_ok=True)
    got = []
    names = sorted({f"{t.split('_')[0]}.asf" for t in trials} | {f"{t}.amc" for t in trials})
    for name in names:
        out = d / name
        if not out.exists():
            subject = name.split("_")[0].split(".")[0]
            url = f"http://mocap.cs.cmu.edu/subjects/{subject}/{name}"
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed public host)
                out.write_bytes(r.read())
        got.append(out)
    return got


def spec_trials(spec: str = "arena_moves.yaml") -> list[str]:
    """Every CMU trial the arena move spec fits motion from."""
    from fightkit.core.config import load_yaml

    return sorted({str(m["mocap"]["trial"]) for m in load_yaml(spec)["moves"] if "mocap" in m})


def load_trial(trial: str, root: str | Path | None = None, fps: float = OUT_FPS) -> np.ndarray:
    """``"135_04"`` -> ``(T, 24, 3)`` metres at ``fps`` (y up; CMU's own body proportions)."""
    d = Path(root) if root else CMU_DIR
    subject = trial.split("_")[0]
    asf = parse_asf(d / f"{subject}.asf")
    amc = parse_amc(d / f"{trial}.amc")
    j = amc_to_skeleton(forward_kinematics(asf, amc), asf.length_unit)
    return _resample(j, SRC_FPS, fps) if fps != SRC_FPS else j


if __name__ == "__main__":
    files = download(spec_trials())
    print(f"{len(files)} CMU files in {CMU_DIR}")
