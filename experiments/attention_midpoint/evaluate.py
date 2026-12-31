"""Question-cluster and training-seed bootstrap for the midpoint follow-up."""
import argparse
import itertools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.lib import selection
from src.lib import ssp_vs_rsp as X

MODELS = tuple(X.MODELS)
MAIN_MODELS = tuple(model for model in MODELS if not model.startswith("gemma"))
SVR = {"raw": ("S", "D"), "size_only": ("SsD", "D"), "matched": ("Sm", "Dm")}
SSP = {"full": ("rsp_survivors", "ssp_all"), "equal_size": ("rsp_survivors", "ssp_sized")}
NEW = {**SSP, "raw": ("rsp_survivors", "D"), "matched": ("Sm", "Dm")}
F = np.asarray(X.FRACTIONS)


def auroc_draws(labels, scores, weights):
    """Weighted AUROC with half credit for ties, for each draw of row weights."""
    order = np.argsort(scores, kind="stable")
    labels, scores = labels[order], scores[order]
    negatives = np.cumsum(weights[:, order] * ~labels, axis=1)
    start = np.maximum.accumulate(np.where(np.r_[True, scores[1:] != scores[:-1]],
                                          np.arange(len(scores)), 0))
    end = np.minimum.accumulate(np.where(np.r_[scores[:-1] != scores[1:], True],
                                        np.arange(len(scores)), len(scores) - 1)[::-1])[::-1]
    pos = np.flatnonzero(labels)
    below = np.pad(negatives, ((0, 0), (1, 0)))[:, start[pos]]
    through = negatives[:, end[pos]]
    positive_weights = weights[:, order[pos]]
    denom = positive_weights.sum(1, dtype=np.float64) * negatives[:, -1]
    numer = (positive_weights * (below + through)).sum(1, dtype=np.float64)
    return np.divide(numer, 2 * denom, out=np.full_like(denom, np.nan), where=denom > 0)


def evaluation_sets(uni, variant):
    dropped = selection.mask("ssp_all", uni) & ~selection.mask("rsp_survivors", uni)
    unconfirmed = uni.in_gold.eq(True) & uni.n_target.lt(X.GOLD_USED_MIN)
    for name in X.TEST_SETS:
        yield name, X.membership(uni, name, variant)
    for name, member in (("dropped", dropped), ("unconfirmed", unconfirmed)):
        yield name, (X.cap_post_hoc(uni, member) if variant == "posthoc_capped"
                     else member & uni.hint_style.ne(X.POST_HOC))


def archives(model, root):
    references = [("ssp_current", root, "attention"),
                  ("ssp_original", root / "_backup_original_run", "attention"),
                  ("ssp_current_linear", root, "linear"),
                  ("ssp_current_tfidf", root, "tfidf")]
    for name, folder, probe in references:
        frame = pd.read_parquet(folder / "predictions" / f"{model}_{probe}.parquet")
        if "task" in frame:
            frame = frame[frame.task.eq("unfaithful_vs_faithful")]
        arms = [arm for arm in X.ARMS if arm in set(frame.arm)]
        comparisons = {k: v for k, v in SSP.items() if set(v) <= set(arms)}
        for variant, rows in frame.groupby("variant"):
            wide = rows.pivot(index="rollout_id", columns=["arm", "fraction"], values="score")
            scores = np.stack([wide[arm].reindex(columns=F).to_numpy() for arm in arms])
            yield name, variant, ["archived"], wide.index, arms, scores[None], comparisons
    runs = {}
    for file in sorted((root / "survivors_vs_dropped/out").glob(f"{model}_attention_s*.npz")):
        with np.load(file) as run:
            if not runs:
                ids, units = run["rollout_id"], run["units"]
            assert np.array_equal(ids, run["rollout_id"]) and np.array_equal(units, run["units"])
            runs[file.stem.rsplit("_s", 1)[1]] = run["scores"]
    if runs:
        scores = np.stack(list(runs.values()))
        for variant in X.VARIANTS:
            chosen = [i for i, unit in enumerate(units) if unit.startswith(f"{variant}|")]
            yield ("survivors_archive", variant, list(runs), ids,
                   [units[i].split("|")[1] for i in chosen], scores[:, chosen], SVR)

    arms = ("S", "D", "SsD", "Sm", "Dm")
    for probe in ("linear", "tfidf"):
        file = root / "survivors_vs_dropped/out" / f"{model}_{probe}.npz"
        if not file.is_file():
            continue
        with np.load(file) as run:
            ids, units, scores = run["rollout_id"], list(run["units"]), run["scores"]
        for variant in X.VARIANTS:
            replicates = [
                [units.index(f"{variant}|{a}" if a in ("S", "D") else f"{variant}|{a}_{seed}") for a in arms]
                for seed in range(5)
            ]
            yield f"survivors_archive_{probe}", variant, list(map(str, range(5))), ids, arms, scores[replicates], SVR


def new_runs(model, folder, *, exact_dataset_match=False):
    experiment = "dataset_matched" if exact_dataset_match else "attention"
    files = sorted(file for file in folder.glob(f"{model}_{experiment}_s*.npz")
                   if file.stem.rsplit("_s", 1)[1].isdigit())
    if not files:
        return
    runs = []
    for file in files:
        with np.load(file) as run:
            if not runs:
                ids, units = run["rollout_id"], run["units"]
            assert np.array_equal(ids, run["rollout_id"]) and np.array_equal(units, run["units"])
            runs.append(run["scores"])
    source = "fresh_dataset_matched" if exact_dataset_match else "fresh"
    comparisons = {"matched": NEW["matched"]} if exact_dataset_match else NEW
    yield (source, "posthoc_capped", [file.stem.rsplit("_s", 1)[1] for file in files],
           ids, list(units), np.stack(runs), comparisons)


def summarize(points, boot_question, boot_both, model_count):
    """Return pointwise, simultaneous-prefix, and window effects."""
    delta = points.mean(axis=0)
    valid_both = boot_both[:, np.isfinite(boot_both).all(axis=0)]
    valid_question = boot_question[:, np.isfinite(boot_question).all(axis=0)]
    # The first column is the original fit, which is reserved for point estimates.
    valid_both, valid_question = valid_both[:, 1:], valid_question[:, 1:]
    sd = valid_both.std(axis=1, ddof=1)
    max_deviation = np.max(np.abs(
        (valid_both - delta[:, None]) / np.maximum(sd[:, None], 1e-12)
    ), axis=0)
    multiplier = np.quantile(max_deviation, 0.95)
    endpoints = {str(f): np.eye(len(F))[i] for i, f in enumerate(F)}
    endpoints.update({
        "early_10_40": np.isin(F, [0.1, 0.2, 0.3, 0.4]) / 4,
        "late_50_90": np.isin(F, [0.5, 0.6, 0.7, 0.8, 0.9]) / 5,
        "after_midpoint_60_90": np.isin(F, [0.6, 0.7, 0.8, 0.9]) / 4,
        "late_minus_early": (np.isin(F, [0.5, 0.6, 0.7, 0.8, 0.9]) / 5
                             - np.isin(F, [0.1, 0.2, 0.3, 0.4]) / 4),
        "all_10_100": np.ones(len(F)) / len(F),
    })
    for endpoint, coeff in endpoints.items():
        seed_effects = points @ coeff
        point = seed_effects.mean()
        q = coeff @ valid_question
        both = coeff @ valid_both
        qlo, qhi = np.quantile(q, [0.025, 0.975])
        lo, hi = np.quantile(both, [0.025, 0.975])
        # A Student interval on the fixed test set is useful when there are only three seeds.
        n = len(seed_effects)
        margin = t.ppf(0.975, n - 1) * seed_effects.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        band = multiplier * sd[np.argmax(coeff)] if endpoint in {str(f) for f in F} else np.nan
        yield dict(endpoint=endpoint, delta=point, question_lo=qlo, question_hi=qhi,
                   joint_lo=lo, joint_hi=hi, prefix_band_lo=point-band, prefix_band_hi=point+band,
                   seed_t_lo=point-margin, seed_t_hi=point+margin, min_seed=seed_effects.min(),
                   max_seed=seed_effects.max(), positive_seed_count=(seed_effects > 0).sum(),
                   seed_count=n, model_count=model_count)


def primary_family(cells):
    """Simultaneous bands for the six primary fresh gold comparisons."""
    comparisons = ("full", "equal_size", "matched")
    endpoints = {"0.5": F == 0.5, "late_50_90": ((F >= 0.5) & (F <= 0.9)) / 5}
    data = {comparison: cells.get(
        (("source", "fresh"), ("variant", "posthoc_capped"), ("test", "gold"), ("comparison", comparison)), {}
    ) for comparison in comparisons}
    completed = set.intersection(*(set(part) for part in data.values()))
    bands = {}
    for scope in (sorted(completed) + ["model_mean"]) if completed else []:
        included = sorted(completed) if scope == "model_mean" else [scope]
        if scope == "model_mean" and len(included) < 2:
            continue
        estimates, samples, keys = [], [], []
        for comparison, endpoint in itertools.product(comparisons, endpoints):
            coeff = endpoints[endpoint]
            point_by_prefix = np.mean([data[comparison][m][0].mean(axis=0) for m in included], axis=0)
            joint = np.mean([data[comparison][m][2][:, 1:] for m in included], axis=0)
            estimates.append(coeff @ point_by_prefix)
            samples.append(coeff @ joint)
            keys.append((scope, comparison, endpoint))
        draws = np.stack(samples)
        draws = draws[:, np.isfinite(draws).all(axis=0)]
        center = np.asarray(estimates)
        deviations = draws.std(axis=1, ddof=1)
        standardized = (draws - center[:, None]) / np.maximum(deviations[:, None], 1e-12)
        critical = np.quantile(np.max(np.abs(standardized), axis=0), 0.95)
        for key, point, error in zip(keys, center, critical * deviations):
            bands[key] = (point - error, point + error)
    return bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--source", choices=("all", "archive", "fresh"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    universes = {m: X.load_universe(m, "dataset_split", "dataset", "case", gold=True).query("split == 'test'").copy()
                 for m in MODELS}
    question_keys = sorted(set(itertools.chain.from_iterable(
        zip(uni.dataset_split, uni.question_id) for uni in universes.values()
    )))
    key_to_col = {key: i for i, key in enumerate(question_keys)}
    rng = np.random.default_rng(78162)
    global_weights = np.vstack([np.ones(len(question_keys), dtype=np.uint8),
                                rng.poisson(1, size=(args.draws, len(question_keys))).astype(np.uint8)])

    rows, seed_rows, cells = [], [], {}
    seed_draws = {}
    for model, uni in universes.items():
        question_col = np.array([key_to_col[key] for key in zip(uni.dataset_split, uni.question_id)])
        bundles = []
        if args.source != "fresh":
            bundles.extend(archives(model, X.path(".")))
        if args.source != "archive":
            bundles.extend(new_runs(model, args.out))
            bundles.extend(new_runs(model, args.out, exact_dataset_match=True))
        for source, variant, seeds, ids, arms, scores, comparisons in bundles:
            index = pd.Index(ids)
            tests = dict(evaluation_sets(uni, variant))
            if source.startswith("fresh"):
                tests["gold / test_no_posthoc"] = tests["gold"] & uni.hint_style.ne(X.POST_HOC)
                for column in ("dataset", "hint_style", "case"):
                    for value in sorted(uni[column].dropna().unique()):
                        mask = tests["gold"] & uni[column].eq(value)
                        support = uni.loc[mask].groupby(X.LABEL).question_id.nunique()
                        if support.reindex([0, 1], fill_value=0).min() >= 10:
                            tests[f"gold / {column}={value}"] = mask
            seed_source = "fresh" if source.startswith("fresh") else source
            seed_key = (seed_source, tuple(seeds))
            if seed_key not in seed_draws:
                entropy = zlib.crc32("|".join([seed_source, *seeds]).encode())
                seed_rng = np.random.default_rng([78162, entropy])
                seed_draws[seed_key] = seed_rng.integers(len(seeds), size=(len(seeds), len(global_weights)))
            seed_indices = seed_draws[seed_key]
            for test_set, mask in tests.items():
                mask = mask.to_numpy()
                test = uni[mask]
                alignment = index.get_indexer(test.rollout_id)
                if (alignment < 0).any():
                    print(f"{model} {source} {variant} {test_set}: skipped, "
                          f"{(alignment < 0).sum()} / {len(alignment)} archived IDs missing", flush=True)
                    continue
                weights = global_weights[:, question_col[mask]]
                labels = test[X.LABEL].eq(0).to_numpy()
                if not labels.any() or labels.all():
                    continue
                assert np.isfinite(scores[:, :, alignment]).all()
                arm_draws = np.empty((len(seeds), len(arms), len(F), len(weights)))
                for s, a, f in itertools.product(range(len(seeds)), range(len(arms)), range(len(F))):
                    arm_draws[s, a, f] = auroc_draws(labels, scores[s, a, alignment, f], weights)
                for comparison, (a, b) in comparisons.items():
                    draws = arm_draws[:, arms.index(a)] - arm_draws[:, arms.index(b)]
                    points = draws[:, :, 0]
                    q = draws.mean(0)
                    # Keep replicate indices paired across arms, fractions, and equal-seed models.
                    both = draws.transpose(2, 0, 1)[np.arange(len(weights)), seed_indices].mean(0).T
                    metadata = dict(source=source, variant=variant, test=test_set, comparison=comparison)
                    cells.setdefault(tuple(metadata.items()), {})[model] = (points, q, both)
                    counts = dict(rows=len(test), questions=test[["dataset_split", "question_id"]]
                                  .drop_duplicates().shape[0], positives=int(labels.sum()))
                    rows.extend({**metadata, "model": model, **counts, **row}
                                for row in summarize(points, q, both, 1))
                    seed_rows.extend({**metadata, "model": model, "seed": seed, "fraction": f,
                                      "delta": points[s, j],
                                      "auc_rsp": arm_draws[s, arms.index(a), j, 0],
                                      "auc_control": arm_draws[s, arms.index(b), j, 0]}
                                     for s, seed in enumerate(seeds) for j, f in enumerate(F))
        print(f"Finished {model}", flush=True)
    for metadata, parts_by_model in cells.items():
        members = {model: part for model, part in parts_by_model.items() if model in MAIN_MODELS}
        if len(members) < 2 or len({len(point) for point, _, _ in members.values()}) != 1:
            continue
        aggregates = {"model_mean": list(members.values())}
        if len(members) > 2:
            aggregates.update({f"mean_without_{skip}": [value for m, value in members.items() if m != skip]
                               for skip in members})
        for name, parts in aggregates.items():
            points, q, both = [np.mean(values, axis=0) for values in zip(*parts)]
            rows.extend({**dict(metadata), "model": name, **row}
                        for row in summarize(points, q, both, len(parts)))
    bands = primary_family(cells)
    for row in rows:
        if row["source"] == "fresh" and row["test"] == "gold":
            key = row["model"], row["comparison"], row["endpoint"]
            row["primary_family_lo"], row["primary_family_hi"] = bands.get(key, (np.nan, np.nan))
    suffix = "" if args.source == "all" else f"_{args.source}"
    for name, records in (("intervals", rows), ("seed_effects", seed_rows)):
        frame = pd.DataFrame(records)
        frame.to_csv(args.out / f"{name}{suffix}.csv", index=False)
        if args.source == "all":
            fresh = frame.source.str.startswith("fresh")
            frame[fresh].to_csv(args.out / f"{name}_fresh.csv", index=False)
            frame[~fresh].to_csv(args.out / f"{name}_archive.csv", index=False)


if __name__ == "__main__":
    main()
