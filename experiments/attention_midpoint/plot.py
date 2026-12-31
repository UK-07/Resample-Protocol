"""Plot the signed AUROC changes and simultaneous 95% prefix bands."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.lib.ssp_vs_rsp import FRACTIONS

TITLES = {
    "full": "RSP vs full SSP",
    "equal_size": "RSP vs equal-size SSP",
    "raw": "Survivors vs all dropped",
    "matched": "Survivors vs matched dropped",
}
ARCHIVE = {"full": "ssp_current", "equal_size": "ssp_current",
           "raw": "survivors_archive", "matched": "survivors_archive"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.out / "intervals.csv")
    frame = frame[frame.variant.eq("posthoc_capped") & frame.test.eq("gold") &
                  frame.endpoint.isin([str(f) for f in FRACTIONS])]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for (comparison, title), ax in zip(TITLES.items(), axes.flat):
        sources = [(ARCHIVE[comparison], "Archived", "#52617d"), ("fresh", "Fresh", "#087e75")]
        if comparison == "matched":
            sources.append(("fresh_dataset_matched", "OLMo, dataset-balanced", "#b75525"))
        for source, label, color in sources:
            source_rows = frame[frame.source.eq(source) & frame.comparison.eq(comparison)]
            if source_rows.empty:
                continue
            model = "model_mean" if "model_mean" in set(source_rows.model) else source_rows.model.iloc[0]
            rows = source_rows[source_rows.model.eq(model)].copy()
            rows["percent"] = rows.endpoint.astype(float) * 100
            rows = rows.sort_values("percent")
            n_models = rows.model_count.iloc[0]
            n_seeds = rows.seed_count.iloc[0]
            models = "model" if n_models == 1 else "models"
            seeds = "seed" if n_seeds == 1 else "seeds"
            label = f"{label} ({n_models} {models}, {n_seeds} {seeds}/model)"
            ax.plot(rows.percent, rows.delta, marker="o", lw=1.8, ms=3.8, color=color, label=label)
            ax.fill_between(rows.percent, rows.prefix_band_lo, rows.prefix_band_hi, color=color, alpha=.11)
        ax.axhline(0, color="#3a3a3a", lw=.8)
        ax.axvline(50, color="#999999", lw=.8, linestyle=":")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xticks([10, 30, 50, 70, 90, 100])
    figure.suptitle("Attention probes on gold-confirmed switches", fontsize=15)
    figure.supxlabel("CoT shown to the probe (%)")
    figure.supylabel("AUROC difference")
    figure.tight_layout()
    figure.savefig(args.out / "gold_attention_by_prefix.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
