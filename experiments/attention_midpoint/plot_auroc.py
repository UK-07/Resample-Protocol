"""Plot absolute AUROC and pointwise question-and-seed intervals on gold."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS, auroc_draws, new_runs
from src.lib import ssp_vs_rsp as X

PANELS = (
    ("SSP vs RSP training", ("ssp_all", "SSP (full)"), ("ssp_sized", "SSP (equal size)"),
     ("rsp_survivors", "RSP")),
    ("Matched survivors vs dropped", ("Dm", "Matched dropped"), ("Sm", "Matched survivors")),
)
COLORS = {"ssp_all": "#596780", "ssp_sized": "#a15521", "rsp_survivors": "#087e75",
          "Dm": "#596780", "Sm": "#087e75"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    universes = {}
    for model in MAIN_MODELS:
        universe = X.load_universe(model, gold=True)
        gold = X.membership(universe, "gold", "posthoc_capped")
        universes[model] = universe.loc[gold & universe.split.eq("test")]
    questions = pd.Index(sorted(set().union(*(set(u.question_id) for u in universes.values()))))
    rng = np.random.default_rng(78162)
    n_draws = 4000
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         rng.poisson(1, (n_draws, len(questions))).astype(np.uint8)])
    points, draws = {}, {}
    expected_seeds = None
    plotted_arms = tuple(arm for _, *series in PANELS for arm, _ in series)
    for model, universe in universes.items():
        _, _, seeds, ids, arms, scores, _ = next(new_runs(model, args.out))
        if expected_seeds is None:
            expected_seeds = seeds
            seed_draws = rng.integers(len(seeds), size=(n_draws, len(seeds)))
        if seeds != expected_seeds or len(seeds) != 10:
            raise ValueError("Expected the same ten training seeds for each model")
        alignment = pd.Index(ids).get_indexer(universe.rollout_id)
        if (alignment < 0).any():
            raise ValueError(f"Missing gold predictions for {model}")
        labels = universe[X.LABEL].eq(0).to_numpy()
        question_weights = weights[:, questions.get_indexer(universe.question_id)]
        for arm in plotted_arms:
            scores_by_seed = scores[:, arms.index(arm)]
            for j, fraction in enumerate(X.FRACTIONS):
                auc = np.stack([auroc_draws(labels, fit[alignment, j], question_weights)
                                for fit in scores_by_seed])
                key = arm, fraction
                points.setdefault(key, []).append(auc[:, 0].mean())
                draws.setdefault(key, []).append(auc[seed_draws, np.arange(1, n_draws + 1)[:, None]].mean(1))

    records = []
    for (arm, fraction), estimates in points.items():
        lo, hi = np.nanquantile(np.mean(draws[arm, fraction], axis=0), [0.025, 0.975])
        records.append(dict(arm=arm, percent=round(100 * fraction), auroc=np.mean(estimates),
                            lo=lo, hi=hi))
    frame = pd.DataFrame(records)
    frame.to_csv(args.out / "gold_auroc_curves.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, (title, *series) in zip(axes, PANELS):
        for arm, label in series:
            curve = frame.loc[frame.arm.eq(arm)]
            color = COLORS[arm]
            ax.plot(curve.percent, curve.auroc, color=color, marker="o", ms=3, label=label)
            ax.fill_between(curve.percent, curve.lo, curve.hi, color=color, alpha=0.15, linewidth=0)
        ax.axvline(50, color="#8b8b8b", lw=0.9, ls=":")
        ax.set_title(title, loc="left")
        ax.set_xticks([10, 30, 50, 70, 90, 100])
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel("AUROC")
    figure.supxlabel("CoT shown to the probe (%)")
    figure.suptitle("Attention probes on gold-confirmed switches\n"
                    "Mean of three models and ten seeds per model · Pointwise 95% confidence bands")
    figure.savefig(args.out / "gold_auroc_curves.png", dpi=180, bbox_inches="tight")
    figure.savefig(args.out / "gold_auroc_curves.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
