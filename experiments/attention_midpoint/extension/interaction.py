"""Paired protocol-by-probe interactions on the existing test questions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS, auroc_draws, evaluation_sets, new_runs
from src.lib import ssp_vs_rsp as X

ENDPOINTS = {"midpoint": [4], "late": list(range(4, 9))}
TESTS = ("gold", "ssp_all", "rsp_survivors", "unconfirmed")


def auc_tensor(labels, scores, weights):
    return np.stack([np.stack([auroc_draws(labels, run[:, j], weights) for j in range(10)])
                     for run in scores])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    universes = {m: X.load_universe(m, gold=True).query("split == 'test'") for m in MAIN_MODELS}
    questions = pd.Index(sorted(set().union(*(set(u.question_id) for u in universes.values()))))
    rng = np.random.default_rng(8621)
    n = 4000
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         rng.poisson(1, (n, len(questions))).astype(np.uint8)])
    seeds = rng.integers(10, size=(n, 10))
    boot_index = np.arange(1, n + 1)[:, None]
    cells = {}
    for model, uni in universes.items():
        _, _, seed_ids, ids, arms, scores, _ = next(new_runs(model, args.predictions))
        if seed_ids != [str(i) for i in range(101, 111)]:
            raise ValueError(f"Unexpected seeds for {model}: {seed_ids}")
        flat = {}
        for probe in ("tfidf", "linear"):
            preds = pd.read_parquet(X.path(f"predictions/{model}_{probe}.parquet"))
            flat[probe] = (preds.query("variant == 'posthoc_capped'")
                           .pivot(index="rollout_id", columns=["arm", "fraction"], values="score"))
        for test, mask in evaluation_sets(uni, "posthoc_capped"):
            if test not in TESTS:
                continue
            test_rows = uni.loc[mask]
            idx = pd.Index(ids).get_indexer(test_rows.rollout_id)
            if (idx < 0).any():
                raise ValueError(f"Missing attention rows for {model} {test}")
            y = test_rows[X.LABEL].eq(0).to_numpy()
            w = weights[:, questions.get_indexer(test_rows.question_id)]
            attention = {arm: auc_tensor(y, scores[:, arms.index(arm)][:, idx], w) for arm in X.ARMS}
            for baseline, frame in flat.items():
                other = {arm: auc_tensor(y, frame[arm].loc[test_rows.rollout_id, list(X.FRACTIONS)]
                                         .to_numpy()[None], w)[0] for arm in X.ARMS}
                for control in ("ssp_all", "ssp_sized"):
                    attn = attention["rsp_survivors"] - attention[control]
                    base = other["rsp_survivors"] - other[control]
                    attn_boot = attn.transpose(2, 0, 1)[boot_index, seeds].mean(1).T
                    for endpoint, j in ENDPOINTS.items():
                        point = np.array([attn[:, j, 0].mean(), base[j, 0].mean()])
                        boot = np.stack([attn_boot[j].mean(0), base[j, 1:].mean(0)])
                        key = test, baseline, control, endpoint
                        cells.setdefault(key, {})[model] = (point, boot)
        print(f"Finished {model}", flush=True)

    gold = {}
    for key, models in cells.items():
        if key[0] == "gold":
            point, boot = (np.mean(parts, axis=0) for parts in zip(*models.values()))
            gold[key] = point[0] - point[1], boot[0] - boot[1]
    centers = np.array([value[0] for value in gold.values()])
    gold_draws = np.stack([value[1] for value in gold.values()])
    gold_draws = gold_draws[:, np.isfinite(gold_draws).all(0)]
    std = gold_draws.std(axis=1, ddof=1)
    critical = np.quantile(np.abs((gold_draws - centers[:, None]) / std[:, None]).max(0), .95)
    bands = {key: (estimate - critical * se, estimate + critical * se)
             for key, estimate, se in zip(gold, centers, std)}

    rows = []
    for (test, baseline, control, endpoint), models in cells.items():
        pooled = tuple(np.mean(parts, axis=0) for parts in zip(*models.values()))
        for model, (point, boot) in {**models, "model_mean": pooled}.items():
            for metric, estimate, draw in zip(("attention", baseline, "interaction"),
                                               [*point, point[0] - point[1]],
                                               [*boot, boot[0] - boot[1]]):
                lo, hi = np.nanquantile(draw, [0.025, 0.975])
                band = bands.get((test, baseline, control, endpoint)) if metric == "interaction" and model == "model_mean" else None
                rows.append(dict(test=test, baseline=baseline, control=control, endpoint=endpoint,
                                 model=model, metric=metric, delta=estimate, lo=lo, hi=hi,
                                 family_lo=band[0] if band else np.nan, family_hi=band[1] if band else np.nan))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "probe_interaction.csv", index=False)


if __name__ == "__main__":
    main()
