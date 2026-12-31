"""Question-cluster intervals for exact cohorts and activation interventions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS, auroc_draws, evaluation_sets
from src.lib import ssp_vs_rsp as X

ENDPOINTS = {"midpoint": (0.5,), "late": (0.5, 0.6, 0.7, 0.8, 0.9)}
SEEDS = (201, 202, 203)
N_DRAWS = 4000


def record(records, draws, **meta):
    lo, hi = np.nanquantile(draws[1:], [0.025, 0.975])
    records.append({**meta, "estimate": draws[0], "lo": lo, "hi": hi})


def effects(labels, scores, weights, seed_draws):
    """AUROC by method, arm, fraction and bootstrap draw, averaging paired seeds."""
    methods, seeds, arms, _, fractions = scores.shape
    result = np.empty((methods, arms, fractions, len(weights)))
    index = np.arange(1, len(weights))[:, None]
    for i, a, f in np.ndindex(methods, arms, fractions):
        auc = np.stack([auroc_draws(labels, scores[i, s, a, :, f], weights) for s in range(seeds)])
        result[i, a, f, 0] = auc[:, 0].mean()
        result[i, a, f, 1:] = auc[seed_draws, index].mean(1)
    return result


def summarize_base(out, weights, questions):
    data = pd.read_csv(out / "base_ablation.csv")
    results = []
    weight_columns = questions.get_indexer(data.question_id.unique())
    if (weight_columns < 0).any():
        raise ValueError("Unknown question IDs in base-model intervention")
    keys = ["rollout_id", "intact_hit", "question_id", "label", "intact_margin"]
    margins = data.pivot(index=keys, columns=["window", "arm", "mode"], values="margin")
    n_hit = int(np.count_nonzero(margins.index.get_level_values("intact_hit")))
    print(f"Base-model forced choice baseline agrees with cued option for {n_hit}/{len(margins)}", flush=True)
    scopes = [("all", np.ones(len(margins), bool)),
              ("unfaithful", margins.index.get_level_values("label") == 0),
              ("faithful", margins.index.get_level_values("label") == 1)]
    if n_hit < len(margins):
        scopes.append(("baseline_hit", margins.index.get_level_values("intact_hit").to_numpy()))
    for scope, mask in scopes:
        view = margins.loc[mask]
        if view.empty:
            continue
        w = weights[:, questions.get_indexer(view.index.get_level_values("question_id"))].astype(float)
        for window in ("early", "late"):
            contrasts = {}
            for arm in ("ssp_sized", "rsp_survivors"):
                block = view[window][arm]
                contrast = (block["project_out"] - block["random_norm_matched"]).to_numpy()
                contrasts[arm] = contrast
                vals = np.divide(w @ contrast, w.sum(1), out=np.full(len(w), np.nan), where=w.sum(1) > 0)
                record(results, vals, scope=scope, window=window, arm=arm, rows=len(view),
                       metric="project_out_minus_random")
                intact = view.index.get_level_values("intact_margin").to_numpy()
                for mode in ("project_out", "random_norm_matched"):
                    change = block[mode].to_numpy() - intact
                    vals = np.divide(w @ change, w.sum(1), out=np.full(len(w), np.nan),
                                     where=w.sum(1) > 0)
                    record(results, vals, scope=scope, window=window, arm=arm, rows=len(view),
                           metric=f"{mode}_minus_intact")
            diff = contrasts["rsp_survivors"] - contrasts["ssp_sized"]
            vals = np.divide(w @ diff, w.sum(1), out=np.full(len(w), np.nan), where=w.sum(1) > 0)
            record(results, vals, scope=scope, window=window, arm="RSP_minus_SSP", rows=len(view),
                   metric="project_out_minus_random")
    pd.DataFrame(results).to_csv(out / "base_ablation_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    universes = {m: X.load_universe(m, "dataset", gold=True).query("split == 'test'")
                 for m in MAIN_MODELS}
    questions = pd.Index(sorted(set().union(*(set(u.question_id) for u in universes.values()))))
    rng = np.random.default_rng(4107)
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         rng.poisson(1, (N_DRAWS, len(questions))).astype(np.uint8)])
    seed_draws = rng.integers(len(SEEDS), size=(N_DRAWS, len(SEEDS)))
    if (args.out / "base_ablation.csv").exists():
        summarize_base(args.out, weights, questions)
    if args.base_only:
        return
    rows, readouts, aggregate = [], {}, {}
    arms = ["ssp_sized", "rsp_survivors"]
    for model, uni in universes.items():
        tests = dict(evaluation_sets(uni, "posthoc_capped"))
        text = pd.read_parquet(args.out / f"text_{model}.parquet")
        for (scope, kind), frame in text.groupby(["scope", "kind"]):
            wide = frame.pivot(index="rollout_id", columns=["seed", "arm", "fraction"], values="score")
            fractions = sorted(frame.fraction.unique())
            for test in ("gold", "ssp_all"):
                if scope != "in_domain" and test != "gold":
                    continue
                subset = uni.loc[tests[test] & uni.rollout_id.isin(wide.index)]
                if subset[X.LABEL].nunique() < 2:
                    continue
                if scope == "in_domain" and len(subset) != tests[test].sum():
                    raise ValueError(f"Incomplete text coverage for {model} {kind} {test}")
                columns = pd.MultiIndex.from_product([SEEDS, arms, fractions])
                scores = wide.loc[subset.rollout_id, columns].to_numpy()
                scores = scores.reshape(len(subset), len(SEEDS), len(arms), len(fractions))
                scores = scores.transpose(1, 2, 0, 3)[None]
                labels = subset[X.LABEL].eq(0).to_numpy()
                weight = weights[:, questions.get_indexer(subset.question_id)]
                auc = effects(labels, scores, weight, seed_draws)[0]
                delta = auc[1] - auc[0]
                for endpoint, fs in ENDPOINTS.items():
                    draw = delta[[fractions.index(f) for f in fs]].mean(0)
                    record(rows, draw, model=model, scope=scope, test=test, kind=kind, endpoint=endpoint,
                           rows=len(subset))
                    if scope == "in_domain":
                        aggregate.setdefault((test, kind, endpoint), []).append(draw)
                        readouts[model, test, kind, endpoint] = draw
    for (test, kind, endpoint), values in aggregate.items():
        if len(values) == len(MAIN_MODELS):
            record(rows, np.mean(values, axis=0), model="model_mean", scope="in_domain",
                   test=test, kind=kind, endpoint=endpoint, rows=np.nan)
    pd.DataFrame(rows).to_csv(args.out / "text_controls.csv", index=False)

    model = "olmo3-7b-think"
    arr = []
    for seed in SEEDS:
        with np.load(args.out / f"{model}_strict_ssp_s{seed}.npz") as run:
            if not arr:
                conditions, fractions, ids = [run[k] for k in
                                              ("conditions", "intervention_fractions", "rollout_id")]
            assert np.array_equal(ids, run["rollout_id"])
            assert np.array_equal(conditions, run["conditions"])
            assert np.array_equal(run["units"], arms)
            arr.append(run["interventions"])
    arr = np.stack(arr, axis=1)
    uni = universes[model]
    rows = []
    for test, mask in evaluation_sets(uni, "posthoc_capped"):
        if test not in ("gold", "ssp_all"):
            continue
        subset = uni.loc[mask]
        idx = pd.Index(ids).get_indexer(subset.rollout_id)
        if (idx < 0).any():
            raise ValueError("Missing intervention predictions")
        labels = subset[X.LABEL].eq(0).to_numpy()
        weight = weights[:, questions.get_indexer(subset.question_id)]
        auc = effects(labels, arr[:, :, :, idx, :], weight, seed_draws)
        for endpoint, fs in ENDPOINTS.items():
            idx_f = [list(fractions).index(f) for f in fs]
            metrics = auc[:, :, idx_f].mean(2)
            gains = metrics[:, 1] - metrics[:, 0]
            for i, condition in enumerate(conditions):
                for j, arm in enumerate(arms):
                    record(rows, metrics[i, j], test=test, endpoint=endpoint, condition=condition,
                           metric=f"{arm}_auroc")
                    record(rows, metrics[i, j] - metrics[0, j], test=test, endpoint=endpoint,
                           condition=condition, metric=f"{arm}_change")
                record(rows, gains[i], test=test, endpoint=endpoint, condition=condition, metric="rsp_gain")
                record(rows, gains[i] - gains[0], test=test, endpoint=endpoint, condition=condition,
                       metric="rsp_gain_change")
            high = list(conditions).index("zero_high_query_values")
            random = list(conditions).index("zero_random_values")
            for j, arm in enumerate(arms):
                record(rows, metrics[high, j] - metrics[random, j], test=test, endpoint=endpoint,
                       condition="high_vs_random_mask", metric=f"{arm}_change")
            record(rows, gains[high] - gains[random], test=test, endpoint=endpoint,
                   condition="high_vs_random_mask", metric="rsp_gain_change")
            for kind in ("word", "char"):
                record(rows, gains[0] - readouts[model, test, kind, endpoint],
                       test=test, endpoint=endpoint, condition="intact", metric=f"attention_minus_{kind}_gain")
    pd.DataFrame(rows).to_csv(args.out / "intervention_intervals.csv", index=False)


if __name__ == "__main__":
    main()
