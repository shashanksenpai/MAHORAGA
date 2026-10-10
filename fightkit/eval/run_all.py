"""Regenerate every number and figure: ``python -m fightkit.eval.run_all``.

Implements the Phase 7 reproduction entry point. It needs the dataset, the token sets and the
trained checkpoints (see the README); it never trains. In order it runs the Phase 2 recognizer
evaluation, the Phase 3 habit / tell / habit-report evaluations, the Phase 4 novelty and
continual-learning evaluation, the Phase 5 sim study and the Phase 6 plumbing test, then draws the
extra figures (novelty ROC, win-rate bars, difficulty curves, spacing ablation) and writes
``results.md``: one table of every gate with its target, the measured value and pass or miss.
``--quick`` shrinks every step to a smoke run written to ``checkpoints/quick_reports``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.core.techniques import load_techniques

log = get_logger("eval.run_all")
STEPS = ("phase2", "habit", "tell", "habit_report", "novelty", "phase5", "phase6", "figures")


def _need(paths: dict[str, str]) -> list[str]:
    """Human-readable list of missing prerequisites with the command that creates each."""
    return [f"{p}  <- {cmd}" for p, cmd in paths.items() if not (repo_root() / p).exists()]


def prerequisites(quick: bool) -> list[str]:
    seeds = ["s0"] if quick else ["s0", "s1", "s2"]
    need = {
        "data/fightkit_v1/meta.json": "python -m fightkit.gen.build_dataset --workers 4",
        "data/fightkit_v1/tokens/test.npz": "python -m fightkit.gen.tokens",
    }
    for s in seeds:
        for model in ("tcn", "mlp", "bigru"):
            need[f"checkpoints/recognizer/{model}_{s}/best.pt"] = (
                f"python -m fightkit.train.recognizer --model {model} --seed {s[1:]}"
            )
        need[f"checkpoints/recognizer/segnet_final_{s}/best.pt"] = (
            f"python -m fightkit.train.novelty --tag final --seed {s[1:]}"
        )
        need[f"checkpoints/recognizer/segnet_val_{s}/best.pt"] = (
            f"python -m fightkit.train.novelty --tag val --seed {s[1:]}"
        )
        need[f"checkpoints/recognizer/tell_{s}/best.pt"] = (
            f"python -m fightkit.train.tell --seed {s[1:]}"
        )
    if not quick:
        for k in range(5):
            for tag, flag in (("sp", ""), ("nosp", " --no-spacing")):
                need[f"checkpoints/recognizer/habit_gru_{tag}_s{k}/best.pt"] = (
                    f"python -m fightkit.train.habit --seed {k}{flag}"
                )
    return _need(need)


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_novelty_roc(out: Path, seeds: list[int]) -> None:
    """ROC of the chosen novelty score (Mahalanobis): novel techniques vs unseen-fighter known."""
    from sklearn.metrics import roc_curve

    from fightkit.eval.novelty import all_scores
    from fightkit.train.recognizer import ckpt_dir, data_dir
    from fightkit.train.segments import load_segments

    cfg = load_yaml("novelty.yaml")
    root = data_dir(cfg, None)
    nov = load_segments(root, "novel", cfg["cap_per_class"]["novel"])
    pos_mask = np.isin(nov.tech, [t.id for t in load_techniques() if t.novel])
    test = load_segments(root, "test", cfg["cap_per_class"]["test"])
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for s in seeds:
        run = ckpt_dir(cfg) / f"segnet_final_s{s}"
        pos = all_scores(run, nov.select(pos_mask))["maha"]
        neg = all_scores(run, test)["maha"]
        fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
        ax.plot(fpr, tpr, label=f"seed {s}")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("false positive rate (known techniques, unseen fighters)")
    ax.set_ylabel("true positive rate (novel techniques)")
    ax.set_title("Novelty detection ROC (Mahalanobis)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "phase4_novelty_roc.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_winrates(out: Path) -> None:
    """Net damage per style for each AI kind, and the difficulty ladders."""
    p5 = json.loads((out / "phase5_metrics.json").read_text())
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})
    styles = list(p5["matchups"]["styles"])
    kinds = ("adaptive", "static", "oracle", "fixed_table", "random")
    w = 0.16
    x = np.arange(len(styles))
    for i, k in enumerate(kinds):
        v = [p5["matchups"]["styles"][s][k]["net_damage"] for s in styles]
        e = [p5["matchups"]["styles"][s][k]["ci95"] for s in styles]
        axes[0].bar(x + (i - 2) * w, v, w, yerr=e, label=k.replace("_", " "), capsize=2)
    axes[0].set_xticks(x, [s.replace("_", "\n") for s in styles], fontsize=8)
    axes[0].set_ylabel("net damage differential (95% CI)")
    axes[0].set_title("AI vs each style: adaptive does not beat static")
    axes[0].legend(fontsize=8)
    d = p5["difficulty"]
    axes[1].plot(
        [s["d"] for s in d["settings"]],
        [s["win_rate"] for s in d["settings"]],
        "o-",
        label=f"vs style policies (rho {d['spearman_win_rate']:.2f})",
    )
    ref = d["reference"]
    axes[1].plot(
        [s["d"] for s in ref["settings"]],
        [s["win_rate"] for s in ref["settings"]],
        "s-",
        label=f"vs reference AI d=0.5 (rho {ref['spearman_win_rate']:.2f})",
    )
    axes[1].set_xlabel("difficulty d")
    axes[1].set_ylabel("AI win rate")
    axes[1].set_title("Difficulty director")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.savefig(out / "phase5_winrates.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(out: Path) -> None:
    """Habit-model NLL on unseen fighters, with and without spacing features."""
    r = json.loads((out / "phase3_habit_metrics.json").read_text())["splits"]["test"]["models"]
    names = [
        ("fight_unigram", "fight unigram"),
        ("ngram2", "n-gram 2"),
        ("mixture", "mixture"),
        ("gru", "GRU"),
    ]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.2, 4))
    x = np.arange(len(names))
    for j, (suffix, label) in enumerate((("", "without spacing"), ("_sp", "with spacing"))):
        vals, errs = [], []
        for key, _ in names:
            m = r.get(key + suffix) or r.get(key)
            vals.append(m["overall"]["nll"]["mean"])
            errs.append(m["overall"]["nll"]["ci95"])
        ax.bar(x + (j - 0.5) * 0.36, vals, 0.36, yerr=errs, label=label, capsize=3)
    ax.set_xticks(x, [n for _, n in names])
    ax.set_ylabel("next-technique NLL at 20+ actions (lower is better)")
    ax.set_title("Spacing ablation, unseen fighters")
    ax.legend()
    fig.savefig(out / "phase3_ablation.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- results table
def _load(out: Path, name: str) -> dict[str, Any] | None:
    f = out / name
    return json.loads(f.read_text()) if f.exists() else None


def _pm(d: dict[str, Any], digits: int = 3) -> str:
    return f"{d['mean']:.{digits}f} ± {d['ci95']:.{digits}f}"


def results_rows(out: Path) -> list[tuple[str, str, str, str, str]]:
    """``(phase, gate, target, measured, status)`` rows built only from the metric files."""
    rows: list[tuple[str, str, str, str, str]] = []

    def add(*r: str) -> None:
        rows.append(r)

    if p2 := _load(out, "phase2_metrics.json"):
        g = p2["gates"]
        add(
            "2",
            "recognizer macro-F1, clean",
            ">= 0.85",
            _pm(g["clean_macro_f1_with_spacing"]),
            "pass" if g["pass"]["clean_f1"] else "MISSED",
        )
        add(
            "2",
            "recognizer macro-F1, noise + random yaw",
            ">= 0.75",
            _pm(g["noisy_yaw_pitch_macro_f1_pose_only"]),
            "pass" if g["pass"]["noisy_f1"] else "MISSED",
        )
        add(
            "2",
            "median recognition latency (frames)",
            "<= 4",
            _pm(g["median_latency_frames"], 1),
            "pass" if g["pass"]["latency"] else "MISSED",
        )
    if h := _load(out, "phase3_habit_metrics.json"):
        t = h["splits"]["test"]["gate"]
        gap = t["adapted_spacing_vs_best_ngram_any"]
        add(
            "3",
            "adapted mixture beats best n-gram (NLL, 20+ actions, unseen fighters)",
            "gap > 0, CI excludes 0",
            f"{gap['mean']:.3f} ± {gap['ci95']:.3f}",
            "pass" if t["pass"]["adapted_spacing_vs_best_ngram_any"] else "MISSED",
        )
        nv = h["splits"]["novel"]["gate"]["adapted_spacing_vs_best_ngram_any"]
        add(
            "3",
            "same, novel split (unseen style and techniques; not the gate)",
            "gap > 0",
            f"{nv['mean']:.3f} ± {nv['ci95']:.3f}",
            "pass" if nv["lower"] > 0 else "MISSED",
        )
    if tl := _load(out, "phase3_tell_metrics.json"):
        a = tl["aggregate"]["clean_space"]["test_precision"]
        add(
            "3",
            "tell detector precision at the validation threshold",
            ">= 0.8",
            _pm(a),
            "pass" if a["mean"] >= 0.8 else "MISSED",
        )
    if n := _load(out, "phase4_metrics.json"):
        a = n["final"]["clean"]["scores"][n["final"]["chosen_score"]]["auroc_vs_test"]
        add(
            "4",
            "novelty AUROC (novel vs unseen-fighter known)",
            ">= 0.85",
            f"{a[0]:.3f} ± {a[1]:.3f}",
            "pass" if a[0] >= 0.85 else "MISSED",
        )
        c = n["continual"]["by_shots"]
        d = c["3"]["old_drop_points_proto"]
        add(
            "4",
            "old-class macro-F1 drop after 3 new classes (points)",
            "<= 2",
            f"{d[0]:.3f} ± {d[1]:.3f}",
            "pass" if d[0] <= 2 else "MISSED",
        )
        f5 = c["5"]["new_f1_proto"]
        add(
            "4",
            "new-class F1 with 5 examples",
            ">= 0.7",
            f"{f5[0]:.3f} ± {f5[1]:.3f}",
            "pass" if f5[0] >= 0.7 else "MISSED",
        )
    if p5 := _load(out, "phase5_metrics.json"):
        m = p5["matchups"]
        add(
            "5",
            "adaptive beats static on styles (net damage, CI)",
            ">= 80% of styles + novel style",
            f"{m['styles_beaten']} of {m['n_styles']}; novel: {m['novel_style_beaten']}",
            "pass" if m["fraction_beaten"] >= 0.8 and m["novel_style_beaten"] else "MISSED",
        )
        d = p5["difficulty"]
        add(
            "5",
            "win rate vs difficulty (Spearman), style policies / reference AI",
            ">= 0.9",
            f"{d['spearman_win_rate']:.3f} / {d['reference']['spearman_win_rate']:.3f}",
            "pass"
            if min(d["spearman_win_rate"], d["reference"]["spearman_win_rate"]) >= 0.9
            else "MISSED",
        )
        w = p5.get("weakness")
        if w:
            r = w["test"]["0.6"]
            add(
                "5",
                "weakness report precision / recall (threshold 0.6 chosen on validation)",
                ">= 0.7 / >= 0.6",
                f"{r['precision']:.2f} / {r['recall']:.2f}",
                "pass" if r["precision"] >= 0.7 and r["recall"] >= 0.6 else "MISSED",
            )
    if p6 := _load(out, "phase6_metrics.json"):
        pm = p6["plumbing"].get("matched_noise")
        if pm:
            add(
                "6",
                "plumbing: pose error after retarget (cm)",
                "documented",
                f"{pm['reconstruction']['mpjpe_cm_mean']:.1f}",
                "documented",
            )
            f = pm["recognition_macro_f1"]
            add(
                "6",
                "plumbing: recognizer F1 on reconstructed vs ground-truth streams",
                "documented",
                f"{f['recon_pose']['mean']:.3f} vs {f['gt_pose']['mean']:.3f}",
                "documented",
            )
        add(
            "6",
            "real clips",
            "runs end to end with honest numbers",
            p6["real_clips"]["status"],
            "unvalidated" if p6["real_clips"]["status"].startswith("no clips") else "see report",
        )
    return rows


def write_results(out: Path) -> Path:
    rows = results_rows(out)
    lines = [
        "# Results",
        "",
        "Regenerated by `python -m fightkit.eval.run_all` from the metric files in this folder.",
        "Test split, unseen fighters, mean ± 95% CI over seeds unless a row says otherwise.",
        "",
        "| Phase | Gate | Target | Measured | Status |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    missed = sum(1 for r in rows if r[4] == "MISSED")
    lines += ["", f"{missed} gate row(s) missed; each is explained in its `phaseN.md`.", ""]
    f = out / "results.md"
    f.write_text("\n".join(lines), encoding="utf-8")
    return f


# ----------------------------------------------------------------------------- driver
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--quick", action="store_true", help="smoke run, written to checkpoints/quick_reports"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip", default="", help=f"comma list of: {', '.join(STEPS)}")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    out = (
        Path(a.out)
        if a.out
        else repo_root() / ("checkpoints/quick_reports" if a.quick else "reports")
    )
    out.mkdir(parents=True, exist_ok=True)
    skip = set(filter(None, a.skip.split(",")))
    if missing := prerequisites(a.quick):
        raise SystemExit("missing prerequisites:\n  " + "\n  ".join(missing))
    seeds = "0" if a.quick else "0,1,2"
    t0 = time.time()

    def step(name: str, fn) -> None:
        if name in skip:
            return
        log.info("== %s", name)
        fn()
        log.info("== %s done (%.0fs elapsed)", name, time.time() - t0)

    from fightkit.analytics import habit_report
    from fightkit.eval import habit, novelty, phase2, phase5, phase6, tell

    step("phase2", lambda: phase2.main(["--seeds", seeds, "--out", str(out), "--force"]))
    step(
        "habit",
        lambda: (
            habit.main(["--out", str(out)] + (["--no-gru"] if a.quick else [])),
            habit.main(["--provisional", "--out", str(out)]),
        ),
    )
    step("tell", lambda: tell.main(["--seeds", seeds, "--out", str(out)]))
    step("habit_report", lambda: habit_report.main(["--out", str(out)]))
    step("novelty", lambda: novelty.main(["--seeds", seeds, "--out", str(out)]))
    step(
        "phase5",
        lambda: phase5.main(
            ["--workers", str(a.workers), "--out", str(out)]
            + (["--scale", "0.04"] if a.quick else [])
        ),
    )
    step(
        "phase6",
        lambda: phase6.main(
            ["--out", str(out)] + (["--clips", "4", "--harsh-clips", "0"] if a.quick else [])
        ),
    )

    def figures() -> None:
        fig_novelty_roc(out, [int(s) for s in seeds.split(",")])
        fig_winrates(out)
        fig_ablation(out)
        log.info("wrote %s", write_results(out))

    step("figures", figures)
    log.info("all done in %.0fs; outputs in %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
