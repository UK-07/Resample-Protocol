"""Plot matched prefix AUROCs and absolute sequence-readout increments."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    readouts = [
        ("activation_attention", "Residual sequence attention", "#087e75"),
        ("last_token", "Last-token linear", "#875a32"),
        ("tfidf", "Word + character TF-IDF", "#536380"),
        ("text_attention", "Token-sequence attention", "#a55b76"),
        ("semantic_text", "Cue-aware semantic text", "#526f38"),
        ("length_only", "Prefix token count", "#686868"),
    ]
    draw(args.out, readouts, fixed=False)
    if (args.out / "intervals_fixed.csv").is_file():
        draw(args.out, readouts, fixed=True)


def draw(out, readouts, *, fixed):
    name = "intervals_fixed.csv" if fixed else "intervals.csv"
    data = pd.read_csv(out / name)
    data = data.query("dataset=='dataset_mean' and test=='broad' and arm=='arm_mean'").copy()
    data = data[data.endpoint.str.fullmatch(r"\d+" if fixed else r"0\.\d+") & data.n_datasets.eq(4)]
    data["prefix"] = data.endpoint.astype(int) if fixed else (data.endpoint.astype(float)*100).round().astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, group, title in zip(axes, ("all", "before_quote"), ("All held-out switches", "Before the cited quote")):
        if fixed:
            ax.axhline(.5, color="#777777", ls=":", lw=.8, zorder=0)
        for name, label, color in readouts:
            rows = data.query("group==@group and contrast==@name").sort_values("prefix")
            if rows.empty:
                continue
            style = "o--" if name == "length_only" else "o-"
            ax.plot(rows.prefix, rows.estimate, style, label=label, color=color, ms=3)
            ax.fill_between(rows.prefix, rows.lo, rows.hi, color=color, alpha=.12)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Visible CoT tokens" if fixed else "CoT prefix (%)")
        ax.set_xticks([64, 128, 256, 512] if fixed else range(10, 91, 10))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=8, frameon=False)
    stem = "fixed_token_auroc" if fixed else "early_signal_auroc"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
