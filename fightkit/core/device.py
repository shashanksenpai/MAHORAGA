"""Compute-device selection (CUDA with CPU fallback)."""

from __future__ import annotations

import torch

__all__ = ["describe_device", "get_device"]


def get_device(prefer: str = "auto") -> torch.device:
    """Resolve ``"auto" | "cuda" | "cpu"`` to a ``torch.device``.

    ``"auto"`` and ``"cuda"`` both fall back to CPU when CUDA is unavailable (e.g. the CPU-only
    torch wheel on a laptop), so the same entry point runs locally and on Colab.
    """
    if prefer not in ("auto", "cuda", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'cuda' or 'cpu', got {prefer!r}")
    if prefer != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device(device: torch.device | None = None) -> str:
    """One-line human-readable description, for run logs."""
    device = device or get_device()
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"cuda:{device.index or 0} {p.name} ({p.total_memory / 2**30:.1f} GiB)"
    return f"cpu (torch {torch.__version__}, cuda built={torch.version.cuda is not None})"
