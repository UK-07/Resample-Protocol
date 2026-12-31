"""Compare frozen-probe token interventions by the timing of the archived cue quote."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.early_signal.fit import MODEL
from experiments.attention_midpoint.extension.summarize import effects
from experiments.attention_midpoint.publication.fit_transfer import VARIANT
from src.lib import ssp_vs_rsp as X


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interventions", type=Path, required=True)
    args = parser.parse_args()
    timeline = pd.read_parquet(args.out / "timeline.parquet").set_index("rollout_id")
    universe = X.load_universe(MODEL, "dataset", gold=True)
    arrays = []
    for seed in (201, 202, 203):
        with np.load(args.interventions / f"{MODEL}_strict_ssp_s{seed}.npz") as f:
            if not arrays:
                ids, conditions, fractions = f["rollout_id"], list(f["conditions"]), f["intervention_fractions"]
            assert np.array_equal(ids, f["rollout_id"]) and conditions == list(f["conditions"])
            arrays.append(f["interventions"])
    scores = np.stack(arrays, axis=1)
    assert np.isfinite(scores).all()
    idx = pd.Index(ids)
    qids = pd.Index(sorted(universe.question_id.unique()))
    rng = np.random.default_rng(21106)
    weights = np.vstack([np.ones(len(qids), dtype=np.uint8), rng.poisson(1, (3000, len(qids))).astype(np.uint8)])
    seeds = rng.integers(3, size=(3000, 3))
    rows = []
    for test in ("ssp_all", "gold"):
        true_test = universe.loc[universe.split.eq("test") & X.membership(universe, test, VARIANT)]
        outcomes = true_test[X.LABEL].eq(0).to_numpy()
        values = timeline.loc[true_test.rollout_id]
        positions = idx.get_indexer(true_test.rollout_id)
        assert (positions >= 0).all()
        cols = qids.get_indexer(true_test.question_id)
        results = {}
        for j, f in enumerate(fractions):
            if f < 0.5:
                continue
            cut = values[str(f)]
            for group, mask in (("before", outcomes | values.quote_start.gt(cut).to_numpy()),
                                ("after", outcomes | values.quote_end.le(cut).to_numpy())):
                if min(outcomes[mask].sum(), (~outcomes[mask]).sum()) < 10:
                    continue
                auc = effects(outcomes[mask], scores[:, :, :, positions[mask], j:j+1],
                              weights[:, cols[mask]], seeds).mean(axis=(1, 2))
                effects_at_cut = {}
                for name, treatment, control in (
                        ("top_query_vs_shifted_mask", "zero_high_query_values", "zero_random_values"),
                        ("misalignment_vs_joint_shift", "shift_query", "shift_query_and_value")):
                    effects_at_cut[name] = auc[conditions.index(treatment)] - auc[conditions.index(control)]
                results[group, f] = effects_at_cut
        if all((group, f) in results for group in ("before", "after") for f in fractions[1:]):
            for name in next(iter(results.values())):
                before = np.mean([results["before", f][name] for f in fractions[1:]], axis=0)
                after = np.mean([results["after", f][name] for f in fractions[1:]], axis=0)
                for group, v in (("before", before), ("after", after), ("after_minus_before", after-before)):
                    low, high = np.nanquantile(v[1:], [.025, .975])
                    rows.append(dict(test=test, group=group, contrast=name, estimate=v[0], lo=low, hi=high))
    pd.DataFrame(rows).to_csv(args.out / "quote_intervention_intervals.csv", index=False)


if __name__ == "__main__":
    main()
