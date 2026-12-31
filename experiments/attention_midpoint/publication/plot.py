"""Plot the independent-reroll tradeoff and the dataset-transfer readouts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def reliability(out):
    data = pd.read_csv(out / "reliability_intervals.csv")
    data = data.query("model=='model_mean' and label_scope=='all' and gold_threshold==9 and reroll_threshold>=0")
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for metric, label, color in (("confirmation_precision", "Confirmed among retained", "#087e75"),
                                ("confirmation_recall", "Confirmed examples retained", "#865827"),
                                ("retention", "All examples retained", "#536380")):
        curve = data.loc[data.metric.eq(metric)].sort_values("reroll_threshold")
        ax.plot(curve.reroll_threshold, curve.estimate, "o-", label=label, color=color)
        ax.fill_between(curve.reroll_threshold, curve.lo, curve.hi, color=color, alpha=.15)
    ax.axvline(3, color="#888888", lw=.8, ls=":")
    ax.set_xticks(range(5))
    ax.set_xlabel("Minimum cue-answer count in four rerolls")
    ax.set_ylabel("Fraction")
    ax.set_ylim(.40, 1.02)
    ax.set_title("Cue-answer repeatability in 12 separate rerolls", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"reliability_tradeoff.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def transfer(out):
    data = pd.read_csv(out / "transfer_intervals.csv")
    data = data.query("dataset=='dataset_mean' and endpoint=='50–90%'")
    panels = [("Three-model mean", "model_mean", [
        ("text", "Word + character TF-IDF"), ("residual", "Last-token residual"),
        ("combined", "Text + residual"), ("residual_minus_text", "Residual gain minus text gain"),
        ("combined_minus_text", "Combined gain minus text gain"),
    ]), ("OLMo attention", "olmo3-7b-think", [
        ("text", "Word + character TF-IDF"), ("attention", "Attention"),
        ("attention_minus_text", "Attention gain minus text gain"),
    ])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, (title, model, methods) in zip(axes, panels):
        for test, label, color, offset in (("transfer", "Broad transfer", "#087e75", -.13),
                                           ("gold", "Gold-confirmed transfer", "#536380", .13)):
            for j, (method, _) in enumerate(methods):
                r = data.query("test==@test and model==@model and method==@method").iloc[0]
                lo, hi = ((r.family_lo, r.family_hi) if pd.notna(r.family_lo) else (r.lo, r.hi))
                ax.errorbar(r.delta, j + offset, xerr=[[r.delta-lo], [hi-r.delta]], fmt="o",
                            color=color, capsize=3, ms=4, label=label if j == 0 else None)
        ax.axvline(0, color="#888888", lw=.8)
        ax.set_yticks(range(len(methods)), [label for _, label in methods])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("AUROC effect at 50–90% of CoT")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=9, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"dataset_transfer.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def attention_curves(out):
    data = pd.read_csv(out / "transfer_intervals.csv")
    data = data.query("dataset=='dataset_mean' and model=='olmo3-7b-think' and endpoint!='50–90%'").copy()
    data["prefix"] = data.endpoint.str.rstrip("%").astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True, layout="constrained")
    for ax, test, title in zip(axes, ("transfer", "gold"), ("Broad transfer", "Gold-confirmed transfer")):
        for arm, color in (("ssp", "#536380"), ("rsp", "#087e75")):
            method = f"attention_auroc_{arm}"
            curve = data.query("test==@test and method==@method").sort_values("prefix")
            ax.plot(curve.prefix, curve.delta, "o-", label=arm.upper(), color=color)
            ax.fill_between(curve.prefix, curve.lo, curve.hi, color=color, alpha=.16)
        ax.set_title(title, loc="left")
        ax.set_xlabel("CoT prefix (%)")
        ax.set_xticks(range(50, 91, 10))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC")
    axes[0].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"transfer_attention_auroc.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reliability-only", action="store_true")
    args = parser.parse_args()
    reliability(args.out)
    if not args.reliability_only:
        transfer(args.out)
        attention_curves(args.out)


if __name__ == "__main__":
    main()
