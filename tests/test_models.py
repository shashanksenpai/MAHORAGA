"""Recognizer models: size, shapes, causality and the baseline contracts."""

import pytest
import torch

from fightkit.models.recognizer import BiGRU, CausalTCN, FrameMLP, build_model, count_params
from fightkit.train.features import POSE_DIM, SPACE_DIM

IN, K = POSE_DIM + SPACE_DIM, 39


def test_tcn_is_under_two_million_parameters() -> None:
    m = build_model("tcn", IN, K, width=128, kernel=3, dilations=(1, 2, 4, 8, 16, 32), dropout=0.1)
    assert count_params(m) < 2_000_000
    assert m.receptive_field == 253  # 1 + 2 (k-1) sum(dilations)


@pytest.mark.parametrize("name", ["tcn", "mlp", "bigru"])
def test_output_shapes(name: str) -> None:
    m = build_model(name, IN, K).eval()
    out = m(torch.randn(2, 50, IN))
    assert out["tech"].shape == out["antic"].shape == (2, 50, K) and out["phase"].shape == (
        2,
        50,
        4,
    )


def test_tcn_is_strictly_causal() -> None:
    torch.manual_seed(0)
    m = CausalTCN(IN, K, width=32).eval()
    x = torch.randn(2, 120, IN)
    base = m(x)
    x2 = x.clone()
    x2[:, 70:] += torch.randn_like(x2[:, 70:]) * 5  # change only the future of frame 69
    pert = m(x2)
    for k in base:
        assert torch.allclose(base[k][:, :70], pert[k][:, :70], atol=1e-5), k
        assert not torch.allclose(base[k][:, 70:], pert[k][:, 70:], atol=1e-3)


def test_tcn_output_does_not_depend_on_padding_length() -> None:
    """Online use: a prefix of the clip gives the same outputs as the full clip."""
    torch.manual_seed(1)
    m = CausalTCN(IN, K, width=32).eval()
    x = torch.randn(1, 100, IN)
    assert torch.allclose(m(x)["tech"][:, :60], m(x[:, :60])["tech"], atol=1e-5)


def test_frame_mlp_is_per_frame_and_bigru_is_not_causal() -> None:
    torch.manual_seed(2)
    x = torch.randn(1, 40, IN)
    mlp = FrameMLP(IN, K).eval()
    shuffled = x[:, torch.randperm(40)]
    assert torch.allclose(
        mlp(x)["tech"].sort(dim=1).values, mlp(shuffled)["tech"].sort(dim=1).values, atol=1e-5
    )
    gru = BiGRU(IN, K, width=16).eval()
    x2 = x.clone()
    x2[:, 14:] += 3
    # the backward direction carries future information to the past (a causal model gives 0 here)
    assert (gru(x)["tech"][:, :10] - gru(x2)["tech"][:, :10]).abs().max() > 1e-7


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError):
        build_model("lstm", IN, K)
