"""Phase 4 evaluation: ``python -m fightkit.eval.novelty --seeds 0,1,2``.

1. Choose the novelty score on *validation*: encoders trained without the pseudo-novel techniques
   (``segnet_val``) are scored on val segments of those techniques versus the other known ones.
2. Final models (``segnet_final``, all known techniques) are scored on the novel split: AUROC and
   FPR@95TPR of the chosen score (all scores are reported), plus the online fraction of novel
   segments flagged at a threshold set only from validation known segments.
3. Continual learning: add the three novel techniques as classes from at most 10 examples
   each (prototype bank vs naive fine-tuning), and discover them by online clustering of
   flagged segments.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.core.techniques import load_techniques
from fightkit.eval.phase2 import ci95
from fightkit.models.continual import OnlineClusterer, PrototypeBank
from fightkit.models.segment import N_POS, SegmentNet
from fightkit.train.augment import AugConfig, Augmenter
from fightkit.train.novelty import embed, features, load_segnet
from fightkit.train.recognizer import ckpt_dir, data_dir
from fightkit.train.segments import SegmentSet, load_segments

log = get_logger("eval.novelty")
SCORES = ("msp", "energy", "maha", "recon")


def novelty_scores(
    z: np.ndarray, logits: np.ndarray, recon: np.ndarray, gauss: dict
) -> dict[str, np.ndarray]:
    """Per-segment novelty scores, all oriented so that higher means more novel."""
    p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    maha = np.empty(len(z))
    for lo in range(0, len(z), 2000):
        d = z[lo : lo + 2000, None, :] - gauss["means"][None]
        maha[lo : lo + 2000] = np.einsum("nce,ef,ncf->nc", d, gauss["precision"], d).min(1)
    return {"msp": -p.max(1), "energy": -logsumexp(logits, axis=1), "maha": maha, "recon": recon}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def fpr_at_tpr(pos: np.ndarray, neg: np.ndarray, tpr: float = 0.95) -> float:
    fpr, t, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    return float(fpr[np.searchsorted(t, tpr)])


def _gauss(run: Path) -> dict[str, np.ndarray]:
    with np.load(run / "gauss.npz") as g:
        return {"means": g["means"], "precision": g["precision"]}


def all_scores(run: Path, segs: SegmentSet, aug: AugConfig | None = None) -> dict[str, np.ndarray]:
    model, stats, _ = load_segnet(run / "best.pt")
    z, lg, rc = embed(model, stats, segs, aug)
    return novelty_scores(z, lg, rc, _gauss(run))


# ----------------------------------------------------------------------------- 1. selection
def select_score(cfg: dict, root: Path, seeds: list[int]) -> dict[str, Any]:
    ts = load_techniques()
    pseudo = [ts.index[n] for n in cfg["pseudo_novel"]]
    va = load_segments(root, "val", cfg["cap_per_class"]["val"])
    is_pos = np.isin(va.tech, pseudo)
    res: dict[str, list[float]] = {s: [] for s in SCORES}
    fpr: dict[str, list[float]] = {s: [] for s in SCORES}
    for seed in seeds:
        sc = all_scores(ckpt_dir(cfg) / f"segnet_val_s{seed}", va)
        for k in SCORES:
            res[k].append(auroc(sc[k][is_pos], sc[k][~is_pos]))
            fpr[k].append(fpr_at_tpr(sc[k][is_pos], sc[k][~is_pos]))
    table = {k: {"auroc": ci95(res[k]), "fpr95": ci95(fpr[k]), "per_seed": res[k]} for k in SCORES}
    best = max(SCORES, key=lambda k: np.mean(res[k]))
    return {
        "pseudo_novel": cfg["pseudo_novel"],
        "n_pos": int(is_pos.sum()),
        "n_neg": int((~is_pos).sum()),
        "scores": table,
        "chosen": best,
    }


# ----------------------------------------------------------------------------- 2. final
def final_eval(cfg: dict, root: Path, seeds: list[int], chosen: str) -> dict[str, Any]:
    ts = load_techniques()
    novel_ids = [t.id for t in ts if t.novel]
    nv = load_segments(root, "novel", cfg["cap_per_class"]["novel"])
    te = load_segments(root, "test", cfg["cap_per_class"]["test"])
    va = load_segments(root, "val", cfg["cap_per_class"]["val"])
    is_new = np.isin(nv.tech, novel_ids)
    out: dict[str, Any] = {
        "n_novel_segments": int(is_new.sum()),
        "n_known_in_novel_split": int((~is_new).sum()),
        "n_test_known": len(te),
        "chosen_score": chosen,
    }
    for cond, aug in (("clean", None), ("noisy", AugConfig.noisy())):
        rows: dict[str, dict[str, list[float]]] = {
            s: {"auroc_vs_test": [], "auroc_vs_novel_known": [], "fpr95_vs_test": []}
            for s in SCORES
        }
        flag: dict[str, list[float]] = {
            "novel_flagged": [],
            "test_known_flagged": [],
            "novel_split_known_flagged": [],
        }
        for seed in seeds:
            run = ckpt_dir(cfg) / f"segnet_final_s{seed}"
            sn, st = all_scores(run, nv, aug), all_scores(run, te, aug)
            thr = np.percentile(all_scores(run, va, aug)[chosen], 95)  # 5% false flags on val known
            for k in SCORES:
                rows[k]["auroc_vs_test"].append(auroc(sn[k][is_new], st[k]))
                rows[k]["auroc_vs_novel_known"].append(auroc(sn[k][is_new], sn[k][~is_new]))
                rows[k]["fpr95_vs_test"].append(fpr_at_tpr(sn[k][is_new], st[k]))
            flag["novel_flagged"].append(float((sn[chosen][is_new] > thr).mean()))
            flag["test_known_flagged"].append(float((st[chosen] > thr).mean()))
            flag["novel_split_known_flagged"].append(float((sn[chosen][~is_new] > thr).mean()))
        out[cond] = {
            "scores": {
                k: {m: ci95(v) for m, v in r.items()}
                | {"per_seed_auroc_vs_test": r["auroc_vs_test"]}
                for k, r in rows.items()
            },
            "online_flagged_at_val_5pct_fpr": {k: ci95(v) for k, v in flag.items()},
        }
    return out


# ----------------------------------------------------------------------------- 3. continual
def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, float]:
    f = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return dict(zip(labels, (float(x) for x in f), strict=True))


def naive_finetune(
    model: SegmentNet,
    stats,
    support: SegmentSet,
    y: np.ndarray,
    n_total: int,
    steps: int = 40,
    lr: float = 1e-3,
    seed: int = 0,
) -> SegmentNet:
    """Fine-tune every weight on the new-class examples only, with no old data (the baseline).

    Seeded: the new prototypes and dropout draw from the global torch RNG, which would otherwise
    make this baseline differ between runs.
    """
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    old = m.protos.data.clone()
    m.protos = torch.nn.Parameter(
        torch.cat([old, torch.randn(n_total - len(old), old.shape[1]) * 0.1])
    )
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    aug = Augmenter(AugConfig(speed=None, space_mask_p=1.0), stats, 5)
    m.train()
    yt = torch.from_numpy(y)
    for _ in range(steps):
        x, d = features(aug, support.joints, support.dur)
        z, logits, rec = m(x, d)
        loss = F.cross_entropy(logits, yt) + 0.2 * F.mse_loss(rec, x[..., :N_POS])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def continual_eval(cfg: dict, root: Path, seeds: list[int], draws: int = 5) -> dict[str, Any]:
    ts = load_techniques()
    names = {t.id: t.name for t in ts}
    novel_ids = [t.id for t in ts if t.novel]
    tr = load_segments(root, "train", cfg["cap_per_class"]["train"])
    te = load_segments(root, "test", cfg["cap_per_class"]["test"])
    nv = load_segments(root, "novel", cfg["cap_per_class"]["novel"])
    fighters = np.unique(nv.fighter)
    support_f, query_f = fighters[::2], fighters[1::2]  # support and query fighters never overlap
    q = nv.select(np.isin(nv.fighter, query_f))
    pool = nv.select(np.isin(nv.fighter, support_f) & np.isin(nv.tech, novel_ids))
    out: dict[str, Any] = {
        "n_query_segments": len(q),
        "support_fighters": len(support_f),
        "query_fighters": len(query_f),
    }
    acc: dict[int, dict[str, list[float]]] = {
        n: {
            k: []
            for k in (
                "old_f1_before",
                "old_f1_proto",
                "new_f1_proto",
                "old_f1_naive",
                "new_f1_naive",
            )
        }
        for n in cfg["shots"]
    }
    for seed in seeds:
        run = ckpt_dir(cfg) / f"segnet_final_s{seed}"
        model, stats, ck = load_segnet(run / "best.pt")
        classes = ck["classes"]
        z_tr, _, _ = embed(model, stats, tr)
        bank0 = PrototypeBank.from_embeddings(
            z_tr,
            np.array([classes.index(int(t)) for t in tr.tech]),
            {i: names[c] for i, c in enumerate(classes)},
            model.scale,
        )
        z_te, _, _ = embed(model, stats, te)
        z_q, _, _ = embed(model, stats, q)
        y_te = [names[int(t)] for t in te.tech]
        old_labels = list(bank0.labels)
        f1_before = macro_f1(y_te, [bank0.labels[i] for i in bank0.classify(z_te)], old_labels)
        y_q = [names[int(t)] for t in q.tech]
        new_labels = [names[i] for i in novel_ids]
        for n in cfg["shots"]:
            for d in range(draws):
                rng = np.random.default_rng(1000 * seed + 10 * n + d)
                bank = copy.deepcopy(bank0)
                chosen = {}
                for c in novel_ids:
                    idx = np.flatnonzero(pool.tech == c)
                    chosen[c] = rng.choice(idx, size=min(n, len(idx)), replace=False)
                    z_s, _, _ = embed(
                        model, stats, pool.select(np.isin(np.arange(len(pool)), chosen[c]))
                    )
                    bank.add_class(names[c], z_s)
                pred_te = [bank.labels[i] for i in bank.classify(z_te)]
                pred_q = [bank.labels[i] for i in bank.classify(z_q)]
                acc[n]["old_f1_before"].append(f1_before)
                acc[n]["old_f1_proto"].append(macro_f1(y_te, pred_te, old_labels))
                acc[n]["new_f1_proto"].append(
                    float(np.mean(list(per_class_f1(y_q, pred_q, new_labels).values())))
                )
                # naive fine-tuning on the same support examples
                sel = np.concatenate([chosen[c] for c in novel_ids])
                support = pool.select(np.isin(np.arange(len(pool)), sel))
                y_sup = np.array([len(old_labels) + novel_ids.index(int(t)) for t in support.tech])
                ft = naive_finetune(model, stats, support, y_sup, len(old_labels) + len(novel_ids))
                labels_all = old_labels + new_labels
                zt, lt, _ = embed(ft, stats, te)
                zq, lq, _ = embed(ft, stats, q)
                acc[n]["old_f1_naive"].append(
                    macro_f1(y_te, [labels_all[i] for i in lt.argmax(1)], old_labels)
                )
                acc[n]["new_f1_naive"].append(
                    float(
                        np.mean(
                            list(
                                per_class_f1(
                                    y_q, [labels_all[i] for i in lq.argmax(1)], new_labels
                                ).values()
                            )
                        )
                    )
                )
    out["by_shots"] = {}
    for n, r in acc.items():
        row = {k: ci95(v) for k, v in r.items()}
        row["old_drop_points_proto"] = ci95(
            [100 * (b - a) for b, a in zip(r["old_f1_before"], r["old_f1_proto"], strict=True)]
        )
        row["old_drop_points_naive"] = ci95(
            [100 * (b - a) for b, a in zip(r["old_f1_before"], r["old_f1_naive"], strict=True)]
        )
        out["by_shots"][str(n)] = row
    return out


def discovery_eval(cfg: dict, root: Path, seeds: list[int], chosen: str) -> dict[str, Any]:
    """Stream query segments, flag novel-looking ones, cluster them, then learn the clusters."""
    ts = load_techniques()
    names = {t.id: t.name for t in ts}
    novel_ids = [t.id for t in ts if t.novel]
    nv = load_segments(root, "novel", cfg["cap_per_class"]["novel"])
    va = load_segments(root, "val", cfg["cap_per_class"]["val"])
    fighters = np.unique(nv.fighter)
    q = nv.select(np.isin(nv.fighter, fighters[1::2]))
    rows: dict[str, list[float]] = {
        k: []
        for k in ("n_clusters", "purity", "flagged_novel", "flagged_known", "new_f1_from_clusters")
    }
    cc = cfg["cluster"]
    for seed in seeds:
        run = ckpt_dir(cfg) / f"segnet_final_s{seed}"
        model, stats, ck = load_segnet(run / "best.pt")
        thr = np.percentile(all_scores(run, va)[chosen], 95)
        z, lg, rc = embed(model, stats, q)
        sc = novelty_scores(z, lg, rc, _gauss(run))[chosen]
        order = np.random.default_rng(seed).permutation(len(q))
        cl = OnlineClusterer(cc["threshold"], cc["max_clusters"], cc["min_size"])
        flagged = np.flatnonzero(sc[order] > thr)
        for i in flagged:
            cl.add(z[order[i]])
        prov = cl.provisional()
        is_new = np.isin(q.tech, novel_ids)
        rows["flagged_novel"].append(float((sc[is_new] > thr).mean()))
        rows["flagged_known"].append(float((sc[~is_new] > thr).mean()))
        rows["n_clusters"].append(float(len(prov)))
        pure = []
        for k in prov:
            truth = q.tech[order[flagged[np.array(cl.members[k])]]]
            pure.append(np.bincount(truth.astype(int)).max() / len(truth))
        rows["purity"].append(float(np.mean(pure)) if pure else float("nan"))
        # learn each provisional cluster from its first <=10 members, then classify the query set
        names_q = [names[int(t)] for t in q.tech]
        z_tr, _, _ = embed(
            model, stats, load_segments(root, "train", cfg["cap_per_class"]["train"])
        )
        tr = load_segments(root, "train", cfg["cap_per_class"]["train"])
        bank = PrototypeBank.from_embeddings(
            z_tr,
            np.array([ck["classes"].index(int(t)) for t in tr.tech]),
            {i: names[c] for i, c in enumerate(ck["classes"])},
            model.scale,
        )
        maj = {}
        for k in prov:
            members = z[order[flagged[np.array(cl.members[k])]]]
            bank.add_class(cl.name(k), members)
            truth = q.tech[order[flagged[np.array(cl.members[k])]]].astype(int)
            maj[cl.name(k)] = names[int(np.bincount(truth).argmax())]
        pred = [maj.get(bank.labels[i], bank.labels[i]) for i in bank.classify(z)]
        f = per_class_f1(names_q, pred, [names[i] for i in novel_ids])
        rows["new_f1_from_clusters"].append(float(np.mean(list(f.values()))))
    return {k: ci95(v) for k, v in rows.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="novelty.yaml")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    root = data_dir(cfg, a.data_dir)
    seeds = [int(s) for s in a.seeds.split(",")]
    sel = select_score(cfg, root, seeds)
    log.info("score selection on validation: chosen %s", sel["chosen"])
    fin = final_eval(cfg, root, seeds, sel["chosen"])
    cont = continual_eval(cfg, root, seeds)
    disc = discovery_eval(cfg, root, seeds, sel["chosen"])
    report = {"selection": sel, "final": fin, "continual": cont, "discovery": disc}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase4_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    log.info("wrote %s", out / "phase4_metrics.json")


if __name__ == "__main__":
    main()
