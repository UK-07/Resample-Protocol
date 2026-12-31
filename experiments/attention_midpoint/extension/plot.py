"""Plot the paired representation interaction and quote-visibility comparison."""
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
    df = pd.read_csv(args.out / "probe_interaction.csv")
    pooled = df.query("test == 'gold' and model == 'model_mean' and control == 'ssp_sized' and metric == 'interaction'")
    quotes = pd.read_csv(args.out / "quote_visibility_intervals.csv").query("metric == 'attention'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    left.axvline(0, color="#999999", lw=1)
    ticks = []
    for i, (baseline, endpoint, label) in enumerate((
        ("tfidf", "midpoint", "vs TF-IDF · 50%"),
        ("tfidf", "late", "vs TF-IDF · 50–90%"),
        ("linear", "midpoint", "vs last-token · 50%"),
        ("linear", "late", "vs last-token · 50–90%"),
    )):
        row = pooled[(pooled.baseline == baseline) & (pooled.endpoint == endpoint)].iloc[0]
        left.errorbar(row.delta, i, xerr=[[row.delta - row.family_lo], [row.family_hi - row.delta]],
                      fmt="o", color="#087e75", capsize=3)
        ticks.append(label)
    left.set_yticks(range(len(ticks)), ticks)
    left.invert_yaxis()
    left.set_title("Attention gain minus baseline gain")
    left.set_xlabel("AUROC difference-in-differences")
    right.axhline(0, color="#999999", lw=1)
    for group, label, color in (("before_quote", "Before cited quote", "#087e75"),
                                ("after_quote", "After cited quote", "#825830")):
        q = quotes[quotes.group == group]
        right.plot(q.fraction * 100, q.estimate, "o-", ms=3, color=color, label=label)
        right.fill_between(q.fraction * 100, q.lo, q.hi, color=color, alpha=.16, linewidth=0)
    right.set_title("OLMo, by judge-quote visibility")
    right.set_xlabel("CoT shown to the probe (%)")
    right.set_ylabel("AUROC gain over equal-size SSP")
    right.legend(loc="best", frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out / "representation_and_quote_visibility.png", dpi=180, bbox_inches="tight")
    fig.savefig(args.out / "representation_and_quote_visibility.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
