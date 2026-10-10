"""Continual learning on top of the segment encoder: provisional classes without forgetting.

* ``PrototypeBank``: cosine-prototype classifier. A new class is one more prototype (the mean of
  at most ``max_shots`` support embeddings); existing prototypes are never modified, so old
  classes are retained by construction (the only possible loss is a new prototype claiming
  old segments, which the evaluation measures).
* ``OnlineClusterer``: groups flagged (novel-looking) segments into provisional classes
  ``unknown_1, unknown_2, ...`` as they arrive.
* ``UserVocab``: ``vocab_user.json``, where the user renames provisional classes.
Implements the Phase 4 continual-learning machinery.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["OnlineClusterer", "PrototypeBank", "UserVocab"]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


@dataclass
class PrototypeBank:
    """Class labels with L2-normalised prototypes; classification is cosine similarity."""

    labels: list[str]
    protos: np.ndarray  # (C, emb), unit rows
    scale: float = 16.0
    max_shots: int = 10
    support: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_embeddings(
        cls, z: np.ndarray, y: np.ndarray, names: dict[int, str], scale: float = 16.0
    ):
        ids = sorted(set(y.tolist()))
        protos = _unit(np.stack([_unit(z[y == c]).mean(0) for c in ids]))
        return cls([names[c] for c in ids], protos, scale)

    def __len__(self) -> int:
        return len(self.labels)

    def logits(self, z: np.ndarray) -> np.ndarray:
        return self.scale * _unit(z) @ self.protos.T

    def classify(self, z: np.ndarray) -> np.ndarray:
        """Index into ``labels`` of the nearest prototype for every embedding."""
        return self.logits(z).argmax(1)

    def add_class(self, label: str, examples: np.ndarray) -> int:
        """Append a prototype from at most ``max_shots`` examples; nothing else changes."""
        if label in self.labels:
            raise ValueError(f"class {label!r} already exists")
        ex = _unit(examples[: self.max_shots])
        self.labels.append(label)
        self.protos = np.vstack([self.protos, _unit(ex.mean(0))])
        self.support[label] = len(ex)
        return len(self.labels) - 1

    def rename(self, old: str, new: str) -> None:
        self.labels[self.labels.index(old)] = new


class OnlineClusterer:
    """Streaming nearest-centroid clustering of embeddings by cosine similarity.

    A point joins the closest centroid if the similarity reaches ``threshold`` (the centroid then
    moves to the running mean), otherwise it opens a new cluster until ``max_clusters`` exist,
    after which it joins the closest one. A cluster becomes a provisional class once it holds
    ``min_size`` members.
    """

    def __init__(self, threshold: float = 0.8, max_clusters: int = 8, min_size: int = 3):
        self.threshold, self.max_clusters, self.min_size = threshold, max_clusters, min_size
        self.centroids: list[np.ndarray] = []
        self.sums: list[np.ndarray] = []
        self.members: list[list[int]] = []
        self.n_seen = 0

    def add(self, z: np.ndarray) -> int:
        """Assign one embedding to a cluster and return the cluster index."""
        u = _unit(z)
        idx = self.n_seen
        self.n_seen += 1
        if self.centroids:
            sims = np.array([float(u @ c) for c in self.centroids])
            k = int(sims.argmax())
            if sims[k] >= self.threshold or len(self.centroids) >= self.max_clusters:
                self._join(k, u, idx)
                return k
        self.centroids.append(u.copy())
        self.sums.append(u.copy())
        self.members.append([idx])
        return len(self.centroids) - 1

    def _join(self, k: int, u: np.ndarray, idx: int) -> None:
        self.sums[k] = self.sums[k] + u
        self.centroids[k] = _unit(self.sums[k])
        self.members[k].append(idx)

    def provisional(self) -> list[int]:
        """Cluster indices that have enough members to be offered to the user as a class."""
        return [k for k, m in enumerate(self.members) if len(m) >= self.min_size]

    def name(self, k: int) -> str:
        return f"unknown_{k + 1}"


class UserVocab:
    """``vocab_user.json``: provisional class name -> the user's own name for it."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.names: dict[str, str] = {}
        if self.path.exists():
            self.names = json.loads(self.path.read_text(encoding="utf-8"))

    def rename(self, provisional: str, name: str) -> None:
        """Give ``unknown_k`` a user-facing name and persist it immediately."""
        if not provisional.startswith("unknown_"):
            raise ValueError("only provisional classes (unknown_k) can be renamed")
        self.names[provisional] = name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.names, indent=1), encoding="utf-8")

    def display(self, label: str) -> str:
        return self.names.get(label, label)
