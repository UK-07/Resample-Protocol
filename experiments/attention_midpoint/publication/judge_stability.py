"""Measure original-to-reroll label agreement with overlap stratification."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS
from experiments.attention_midpoint.publication.reliability import ratio
from src.lib import ssp_vs_rsp as X
from src.lib.paths import resolve_data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reliance = pd.read_csv(resolve_data_path("${DATA_ROOT}/ursa/resample/question_reliance.csv"),
                           usecols=["rollout_id", "k_n", "k_to_hint_count", "k_judged",
                                    "k_unfaithful", "k_faithful"])
    datasets = {}
    for model in MAIN_MODELS:
        universe = X.load_universe(model, "dataset", "dataset_split", "case")
        ssp = X.membership(universe, "ssp_all", "posthoc_capped")
        rows = universe.loc[ssp & universe.split.eq("test")].merge(reliance, on="rollout_id",
                                                                    validate="one_to_one")
        rows = rows.loc[rows.k_n.eq(4) & rows.k_judged.ge(2)].copy()
        assert (rows.k_unfaithful + rows.k_faithful == rows.k_judged).all()
        rows["rsp"] = rows.k_to_hint_count.ge(3)
        rows["agreement"] = np.where(rows[X.LABEL].eq(0), rows.k_unfaithful, rows.k_faithful) / rows.k_judged
        datasets[model] = rows
    questions = pd.Index(sorted(set().union(*(set(frame.question_id) for frame in datasets.values()))))
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         np.random.default_rng(504).poisson(1, (4000, len(questions))).astype(np.uint8)])
    output, effects = [], {}
    strata = ["dataset", "dataset_split", "hint_style", "case", X.LABEL]
    for model, rows in datasets.items():
        weighted = []
        for _, group in rows.groupby(strata):
            survivor = group.rsp.to_numpy()
            quota = min(survivor.sum(), (~survivor).sum())
            if quota == 0:
                continue
            w = weights[:, questions.get_indexer(group.question_id)].astype(float)
            agreement = group.agreement.to_numpy()
            means = np.stack([ratio(w[:, arm] @ agreement[arm], w[:, arm].sum(axis=1))
                              for arm in (~survivor, survivor)])
            weighted.append((quota, means, len(group)))
        quotas, means, ns = zip(*weighted)
        means = np.stack(means)
        q = np.array(quotas)[:, None, None]
        valid_group = np.isfinite(means).all(axis=1, keepdims=True)
        d = ratio(np.nansum(np.where(valid_group, means * q, np.nan), axis=0),
                  (q * valid_group).sum(axis=0))
        effects[model] = np.concatenate([d, (d[1] - d[0])[None]])
        output.append(dict(model=model, eligible=len(rows), overlap_rows=sum(ns), strata=len(means)))
    effects["model_mean"] = np.mean(list(effects.values()), axis=0)
    details = {row["model"]: row for row in output}
    results = []
    for model, draws in effects.items():
        for metric, dist in zip(("dropped", "survivors", "difference"), draws):
            lo, hi = np.nanquantile(dist[1:], [0.025, 0.975])
            results.append(dict(**details.get(model, {"model": model}), metric=metric,
                                estimate=dist[0], lo=lo, hi=hi))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out / "judge_stability.csv", index=False)


if __name__ == "__main__":
    main()
