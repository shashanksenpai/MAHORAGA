"""Loader + preprocessing helpers for the fight-skeleton dataset (numpy only)."""
import glob, json, os
import numpy as np


def load(path):
    """Load all shards in `path` -> (dict of concatenated arrays, meta dict)."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(path, "shard_*.npz")))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}, meta


def canonicalize(j):
    """(..., J, 3) -> root-relative, yaw-aligned (hip line -> +z axis). Works for synthetic and video skeletons."""
    j = j - j[..., :1, :]
    hv = j[..., 13, :] - j[..., 10, :]                       # left hip -> right hip
    ang = np.arctan2(-hv[..., 0], hv[..., 2])                 # rotation about y that maps hv onto +z
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    x, z = j[..., 0], j[..., 2]
    return np.stack([c * x + s * z, j[..., 1], -s * x + c * z], -1)


def mirror(j, perm):
    """Left/right mirror augmentation for root-relative skeletons (flip z, swap L/R joints)."""
    out = j[..., perm, :].copy()
    out[..., 2] *= -1
    return out


def action_segments(action, onset):
    """Run-length segments [(start, end, action_id)] using onset flags (so repeated jabs stay separate)."""
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(action))
    return [(int(s), int(e), int(action[s])) for s, e in zip(starts, ends)]


def action_tokens(action, onset):
    """Sequence of action ids, one per segment: the input for pattern mining / next-action prediction."""
    return np.array([a for _, _, a in action_segments(action, onset)])
