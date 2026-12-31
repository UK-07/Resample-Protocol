"""Show paired AUROC changes from OLMo probe interventions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {
    "mean_values": "Mean pooling",
    "no_content_query": "Zero learned queries",
    "no_position": "Remove position term",
    "shift_query": "Shift queries alone",
    "shift_query_and_value": "Shift queries and values together",
    "zero_high_query_values": "Zero high-query values",
    "zero_random_values": "Zero size-matched control values",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.out / "intervention_intervals.csv").query("test == 'gold' and endpoint == 'late'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.7, 4.8), sharey=True, layout="constrained")
    fields = (
        (left, "Change in each probe’s AUROC", (("ssp_sized_change", "SSP", "#596780", -.11),
                                               ("rsp_survivors_change", "RSP", "#087e75", .11))),
        (right, "Change in the RSP–SSP gap", (("rsp_gain_change", "Paired difference", "#087e75", 0),)),
    )
    for ax, title, metrics in fields:
        ax.axvline(0, c="#888888", lw=.8)
        for metric, label, color, shift in metrics:
            result = data.loc[data.metric.eq(metric)].set_index("condition").loc[list(LABELS)]
            y = [i + shift for i in range(len(result))]
            ax.errorbar(result.estimate, y, xerr=[result.estimate - result.lo, result.hi - result.estimate],
                        fmt="o", ms=4, capsize=2.5, color=color, label=label)
        ax.set_title(title)
        ax.set_xlabel("Δ AUROC")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_yticks(range(len(LABELS)), list(LABELS.values()))
    left.invert_yaxis()
    left.legend(frameon=False, loc="lower left")
    fig.suptitle("OLMo frozen-probe interventions across 50–90% of CoT\n"
                 "Three paired seeds · Pointwise 95% confidence intervals")
    fig.savefig(args.out / "olmo_probe_interventions.png", dpi=180, bbox_inches="tight")
    fig.savefig(args.out / "olmo_probe_interventions.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
