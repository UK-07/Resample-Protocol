"""Out-of-sample confirmation versus the original reroll threshold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS, auroc_draws
from src.lib import ssp_vs_rsp as X
from src.lib.paths import resolve_data_path

THRESHOLDS = range(5)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reliance", type=Path,
                        default=resolve_data_path("${DATA_ROOT}/ursa/resample/question_reliance.csv"))
    args = parser.parse_args()
    rerolls = pd.read_csv(args.reliance, usecols=["rollout_id", "k_n", "k_to_hint_count"])
    rows = {}
    for model in MAIN_MODELS:
        uni = X.load_universe(model, gold=True)
        original = X.membership(uni, "ssp_all", "posthoc_capped")
        known = uni.loc[original & uni.split.eq("test") & uni.n_target.notna()].merge(
            rerolls, on="rollout_id", how="left", validate="one_to_one")
        if not known.k_n.eq(4).all():
            raise ValueError(f"Expected four original rerolls for each validated {model} row")
        expected = known.reliance_label.eq("robust_used")
        if not np.array_equal(expected, known.k_to_hint_count.ge(3)):
            raise ValueError(f"RSP counts disagree with stored membership for {model}")
        if not np.array_equal(known.gold_used, known.n_target.ge(9)):
            raise ValueError(f"Gold threshold disagrees with stored membership for {model}")
        rows[model] = known
    questions = pd.Index(sorted(set().union(*(set(d.question_id) for d in rows.values()))))
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         np.random.default_rng(1243).poisson(1, (4000, len(questions))).astype(np.uint8)])
    results, counts = {}, {}
    for model, data in rows.items():
        for scope, subset in (("all", data), ("unfaithful", data[data[X.LABEL] == 0]),
                              ("faithful", data[data[X.LABEL] == 1])):
            w = weights[:, questions.get_indexer(subset.question_id)].astype(float)
            successes = subset.k_to_hint_count.to_numpy()
            for gold_threshold in (8, 9, 10):
                confirmed = subset.n_target.ge(gold_threshold).to_numpy()
                total = w.sum(axis=1)
                true = w @ confirmed
                baseline = ratio(true, total)
                key = model, scope, gold_threshold, -1
                results[key] = {"count_auroc": auroc_draws(confirmed, successes, w)}
                counts[key] = dict(eligible=len(subset), retained=len(subset))
                for threshold in THRESHOLDS:
                    retained = successes >= threshold
                    kept = w @ retained
                    confirmed_kept = w @ (retained & confirmed)
                    precision = ratio(confirmed_kept, kept)
                    key = model, scope, gold_threshold, threshold
                    results[key] = {"confirmation_precision": precision, "confirmation_recall": ratio(confirmed_kept, true),
                                    "retention": ratio(kept, total), "precision_gain": precision - baseline,
                                    "unconfirmed_rejection": 1 - ratio(kept - confirmed_kept, total - true),
                                    "future_target_rate": ratio(w @ (retained * subset.n_target.to_numpy() / 12), kept)}
                    counts[key] = dict(eligible=len(subset), retained=int(retained.sum()))
    for key in [k for k in results if k[0] == MAIN_MODELS[0]]:
        parts = [results[(m, *key[1:])] for m in MAIN_MODELS]
        results[("model_mean", *key[1:])] = {k: np.mean([p[k] for p in parts], axis=0) for k in parts[0]}
    records = []
    for key, stats in results.items():
        model, scope, gold_threshold, threshold = key
        for metric, samples in stats.items():
            lo, hi = np.nanquantile(samples[1:], [0.025, 0.975])
            records.append(dict(model=model, label_scope=scope, gold_threshold=gold_threshold,
                                reroll_threshold=threshold, metric=metric, estimate=samples[0],
                                lo=lo, hi=hi, **counts.get(key, {})))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out / "reliability_intervals.csv", index=False)


if __name__ == "__main__":
    main()
