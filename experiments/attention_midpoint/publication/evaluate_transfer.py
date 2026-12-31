"""Paired question and cohort-seed bootstrap for dataset transfer."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS
from experiments.attention_midpoint.extension.summarize import effects
from experiments.attention_midpoint.publication.fit_transfer import ARMS, FRACTIONS, METHODS, SEEDS, VARIANT
from src.lib import ssp_vs_rsp as X

N_BOOT = 4000
OLMO = "olmo3-7b-think"
PRIMARY = (("model_mean", "residual_minus_text"), ("model_mean", "combined_minus_text"),
           (OLMO, "attention"), (OLMO, "attention_minus_text"))


def get_attention(out):
    arrays = []
    for seed in SEEDS:
        with np.load(out / f"{OLMO}_dataset_transfer_s{seed}.npz") as run:
            if not arrays:
                ids, arms = run["rollout_id"], run["units"]
            if not (np.array_equal(ids, run["rollout_id"]) and np.array_equal(arms, run["units"])):
                raise ValueError("Attention folds lack a common rollout-ID index")
            arrays.append(run["scores"][:, :, 4:9])
    return pd.Index(ids), list(arms), np.stack(arrays)


def add_effects(values):
    values = dict(values)
    gains = {}
    for method, auc in values.items():
        gains[method] = auc[1] - auc[0]
        for i, arm in enumerate(("ssp", "rsp")):
            gains[f"{method}_auroc_{arm}"] = auc[i]
        if method == "combined":
            for i, arm in enumerate(("ssp", "rsp")):
                gains[f"activation_increment_{arm}"] = auc[i] - values["text"][i]
        if method == "attention":
            for i, arm in enumerate(("ssp", "rsp")):
                gains[f"attention_readout_increment_{arm}"] = auc[i] - values["text"][i]
        if method != "text":
            gains[f"{method}_minus_text"] = gains[method] - (values["text"][1] - values["text"][0])
    return gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flat-only", action="store_true")
    args = parser.parse_args()
    universes = {model: X.load_universe(model, "dataset", gold=True) for model in MAIN_MODELS}
    ids = pd.Index(sorted(set().union(*(set(u.question_id) for u in universes.values()))))
    rng = np.random.default_rng(301990)
    weights = np.vstack([np.ones(len(ids), dtype=np.uint8),
                         rng.poisson(1, (N_BOOT, len(ids))).astype(np.uint8)])
    draws = rng.integers(len(SEEDS), size=(N_BOOT, len(SEEDS)))
    draw_store, seeds_store, levels = {}, {}, {}
    if not args.flat_only:
        aid, a_arms, attention = get_attention(args.out)
    for model, universe in universes.items():
        flat = pd.read_parquet(args.out / f"transfer_{model}.parquet")
        ssp = X.membership(universe, "ssp_all", VARIANT)
        gold = X.membership(universe, "gold", VARIANT)
        for dataset, fold in flat.groupby("dataset"):
            wide = fold.pivot(index="rollout_id", columns=["method", "seed", "arm", "fraction"], values="score")
            columns = pd.MultiIndex.from_product([METHODS, SEEDS, ARMS, FRACTIONS])
            target = universe.dataset.eq(dataset)
            targets = {"transfer": target & ~universe.split.eq("test") & ssp,
                       "gold": target & universe.split.eq("test") & gold}
            for test, member in targets.items():
                rows = universe.loc[member]
                if rows[X.LABEL].nunique() != 2:
                    raise ValueError(f"One-class evaluation for {model} {dataset} {test}")
                y = rows[X.LABEL].eq(0).to_numpy()
                weights_batch = weights[:, ids.get_indexer(rows.question_id)]
                scores = wide.loc[rows.rollout_id, columns].to_numpy()
                scores = scores.reshape(len(rows), len(METHODS), len(SEEDS), len(ARMS), len(FRACTIONS))
                scores = scores.transpose(1, 2, 3, 0, 4)
                methods = list(METHODS)
                if not args.flat_only and model == OLMO:
                    selected = [a_arms.index(f"{dataset}|{arm}") for arm in ARMS]
                    aligned = aid.get_indexer(rows.rollout_id)
                    if (aligned < 0).any():
                        raise ValueError(f"Missing sequence scores for {dataset} {test}")
                    scores = np.concatenate([scores, attention[:, selected][:, :, aligned][None]])
                    methods.append("attention")
                if not np.isfinite(scores).all():
                    raise ValueError("Missing or nonfinite score")
                auc = effects(y, scores, weights_batch, draws)
                per_seed = np.stack([[[[X.auroc(y, scores[m, s, a, :, f])
                                        for f in range(len(FRACTIONS))] for s in range(len(SEEDS))]
                                     for a in range(len(ARMS))] for m in range(len(methods))])
                endpoints = [(f"{round(100 * f)}%", [i]) for i, f in enumerate(FRACTIONS)]
                endpoints.append(("50–90%", list(range(len(FRACTIONS)))))
                for endpoint, select in endpoints:
                    key = (model, dataset, test, endpoint)
                    draw_store[key] = add_effects(zip(methods, auc[:, :, select].mean(axis=2)))
                    seeds_store[key] = add_effects(zip(methods, per_seed[:, :, :, select].mean(axis=3)))
                    levels[key] = dict(rows=len(rows), questions=rows.question_id.nunique(),
                                       positives=int(y.sum()))
        print(f"Evaluated {model}", flush=True)

    for model in MAIN_MODELS:
        keys = [k for k in draw_store if k[0] == model]
        for test, endpoint in sorted({k[2:] for k in keys}):
            parts = [k for k in keys if k[2:] == (test, endpoint)]
            key = (model, "dataset_mean", test, endpoint)
            for store in (draw_store, seeds_store):
                store[key] = {m: np.mean([store[k][m] for k in parts], axis=0)
                              for m in store[parts[0]]}
    for test, endpoint in sorted({k[2:] for k in draw_store}):
        parts = [(m, "dataset_mean", test, endpoint) for m in MAIN_MODELS]
        key = ("model_mean", "dataset_mean", test, endpoint)
        for store in (draw_store, seeds_store):
            common = set.intersection(*(set(store[k]) for k in parts))
            store[key] = {m: np.mean([store[k][m] for k in parts], axis=0) for m in sorted(common)}

    primary = [((m, "dataset_mean", "transfer", "50–90%"), method) for m, method in PRIMARY
               if not args.flat_only or m != OLMO]
    family = np.stack([draw_store[k][m] for k, m in primary])
    family = family[:, np.isfinite(family).all(axis=0)]
    scale = family[:, 1:].std(axis=1, ddof=1)
    critical = np.quantile(np.abs((family[:, 1:] - family[:, :1]) / scale[:, None]).max(axis=0), 0.95)
    bands = {key: (point - critical * sd, point + critical * sd)
             for key, point, sd in zip(primary, family[:, 0], scale)}
    output, seed_rows = [], []
    for key, values in draw_store.items():
        model, dataset, test, endpoint = key
        for method, value in values.items():
            meta = dict(model=model, dataset=dataset, test=test, endpoint=endpoint, method=method)
            lo, hi = np.nanquantile(value[1:], [0.025, 0.975])
            adjusted = bands.get((key, method), (np.nan, np.nan))
            seed_effect = seeds_store[key][method]
            seed_rows.extend({**meta, "seed": seed, "delta": v} for seed, v in zip(SEEDS, seed_effect))
            output.append({**meta, **levels.get(key, {}), "delta": value[0], "lo": lo, "hi": hi,
                           "family_lo": adjusted[0], "family_hi": adjusted[1],
                           "positive_seeds": int((seed_effect > 0).sum())})
    suffix = "_flat" if args.flat_only else ""
    pd.DataFrame(output).to_csv(args.out / f"transfer_intervals{suffix}.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(args.out / f"transfer_seed_effects{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
