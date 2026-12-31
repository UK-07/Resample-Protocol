"""Pair all probe scores by rollout, source training seed, and available prefix."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.early_signal.fit import MODEL, FRACTIONS, groups
from experiments.attention_midpoint.early_signal.fixed import CUTS
from experiments.attention_midpoint.extension.summarize import effects
from experiments.attention_midpoint.publication.fit_transfer import ARMS, SEEDS, VARIANT
from src.lib import ssp_vs_rsp as X

METHODS = ("activation_attention", "last_token", "tfidf", "text_attention")
CONTROLS = METHODS[1:]
EARLY = FRACTIONS[:3]


def predictions(out, previous, seq, semantic, fixed):
    if fixed:
        paths = ["fixed_flat.parquet", "fixed_text_sequence.parquet"]
        if semantic:
            paths.append("fixed_semantic_text.parquet")
        return pd.concat([pd.read_parquet(out / p) for p in paths], ignore_index=True).rename(
            columns={"cut": "fraction"})
    text = pd.read_parquet(out / "text_sequence.parquet") if seq else pd.DataFrame()
    pretrained = pd.read_parquet(out / "semantic_text.parquet") if semantic else pd.DataFrame()
    early = pd.read_parquet(out / "early_flat.parquet")
    later = pd.read_parquet(previous / f"transfer_{MODEL}.parquet")
    later = later[later.method.isin(["text", "residual"])]
    later = later.assign(method=later.method.map({"text": "tfidf", "residual": "last_token"}))
    return pd.concat([text, pretrained, early, later], ignore_index=True)


def inputs(out, previous, include_sequence, include_semantic, fixed=False):
    timeline = pd.read_parquet(out / "timeline.parquet")
    uni = X.load_universe(MODEL, "dataset", gold=True)
    if fixed:
        timeline = timeline[timeline.length.ge(CUTS[-1])].copy()
        uni = uni[uni.rollout_id.isin(timeline.rollout_id)].copy()
        for cut in CUTS:
            timeline[str(cut)] = cut
    uni["eligible"] = X.membership(uni, "ssp_all", VARIANT)
    uni["gold"] = X.membership(uni, "gold", VARIANT)
    timeline = timeline.join(uni.set_index("rollout_id")[["eligible", "gold"]], on="rollout_id", validate="one_to_one")
    wide = predictions(out, previous, include_sequence, include_semantic, fixed).pivot(
        index="rollout_id", columns=["method", "seed", "arm", "fraction"], values="score")
    attention, ids, units = [], None, None
    for seed in SEEDS:
        path = (out / f"{MODEL}_fixed_token_transfer_s{seed}.npz" if fixed else
                previous / f"{MODEL}_dataset_transfer_s{seed}.npz")
        with np.load(path) as run:
            if fixed:
                np.testing.assert_array_equal(run["prefixes"], CUTS)
            if ids is None:
                ids, units = pd.Index(run["rollout_id"]), list(run["units"])
            assert ids.equals(pd.Index(run["rollout_id"])) and units == list(run["units"])
            attention.append(run["scores"])
    return timeline, wide, ids, units, np.stack(attention)


def assess(rows, scores, weights, draws, fraction):
    positive = rows[X.LABEL].eq(0).to_numpy()
    cut = rows[str(fraction)]
    conditions = {
        "all": np.ones(len(rows), dtype=bool),
        "before_quote": (positive | rows.quote_start.gt(cut)).to_numpy(),
        "after_quote": (positive | rows.quote_end.le(cut)).to_numpy(),
    }
    if fraction in (0.2, 0.7):
        conditions["quote_crosses_20_to_70"] = (
            positive | (rows.quote_start.gt(rows["0.2"]) & rows.quote_end.le(rows["0.7"]))
        ).to_numpy()
        conditions["quote_still_ahead_at_70"] = (positive | rows.quote_start.gt(rows["0.7"])).to_numpy()
    for group, member in conditions.items():
        y = positive[member]
        if min(y.sum(), (~y).sum()) < 10:
            continue
        auc = effects(y, scores[:, :, :, member, None], weights[:, member], draws)[:, :, 0]
        yield group, auc, int(y.sum()), int((~y).sum())
    for group, strata in (("within_cue", rows.hint_style),
                          ("within_cue_and_length", rows.hint_style.str.cat(
                              pd.cut(rows.length, [0, 256, 512, 1024, 2048, 4096, np.inf]).astype(str), sep="|"))):
        parts, pair_counts = [], []
        for key in strata.unique():
            member = strata.eq(key).to_numpy()
            y = positive[member]
            if min(y.sum(), (~y).sum()) < 8:
                continue
            parts.append(effects(y, scores[:, :, :, member, None], weights[:, member], draws)[:, :, 0])
            pair_counts.append(int(y.sum() * (~y).sum()))
        if parts:
            yield group, np.average(parts, weights=pair_counts, axis=0), int(positive.sum()), int((~positive).sum())


def contrasts(auc, methods):
    contrasts = {(method, arm): auc[j, k] for j, method in enumerate(methods)
                 for k, arm in enumerate(ARMS)}
    pooled = auc.mean(axis=1)
    contrasts.update({(method, "arm_mean"): pooled[j] for j, method in enumerate(methods)})
    for j, method in enumerate(methods):
        contrasts[(f"{method}_rsp_minus_ssp", "protocol")] = auc[j, 1] - auc[j, 0]
        if j:
            for i, arm in enumerate((*ARMS, "arm_mean")):
                values = auc if i < len(ARMS) else pooled[:, None]
                k = i if i < len(ARMS) else 0
                contrasts[(f"attention_minus_{method}", arm)] = values[0, k] - values[j, k]
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    if args.fixed and args.pilot:
        parser.error("Fixed evaluation requires the sequence-text scores")
    timeline, flat, ids, units, attention = inputs(args.out, args.previous, not args.pilot,
                                                  args.semantic, args.fixed)
    methods = METHODS[:-1] if args.pilot else METHODS
    if args.semantic:
        methods = (*methods, "semantic_text")
    if not args.pilot and not args.fixed:
        methods = (*methods, "length_only")
        uni = X.load_universe(MODEL, "dataset", "dataset_split", gold=True)
        ordered = timeline.set_index("rollout_id").loc[uni.rollout_id]
        labels = uni[X.LABEL].eq(0).to_numpy()
        length = ordered.length.to_numpy()
        direction = {(dataset, seed, arm): (1 if X.auroc(labels[train], length[train]) >= .5 else -1)
                     for dataset, seed, arm, train, _, _, _ in groups(uni)}
    rng = np.random.default_rng(51719)
    questions = pd.Index(sorted(timeline.question_id.unique()))
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         rng.poisson(1, (args.draws, len(questions))).astype(np.uint8)])
    draws = rng.integers(len(SEEDS), size=(args.draws, len(SEEDS)))
    results, sizes = {}, {}
    for dataset, fold in timeline.groupby("dataset"):
        for test, rows in (("broad", fold[fold.eligible & fold.split.ne("test")]),
                           ("gold", fold[fold.gold & fold.split.eq("test")])):
            aligned = ids.get_indexer(rows.rollout_id)
            assert (aligned >= 0).all()
            use = [units.index(f"{dataset}|{arm}") for arm in ARMS]
            w = weights[:, questions.get_indexer(rows.question_id)]
            for i, fraction in enumerate(CUTS if args.fixed else FRACTIONS):
                columns = pd.MultiIndex.from_product(
                    [[m for m in methods[1:] if m != "length_only"], SEEDS, ARMS, [fraction]])
                lexical = flat.loc[rows.rollout_id, columns].to_numpy()
                lexical = lexical.reshape(len(rows), -1, len(SEEDS), len(ARMS)).transpose(1, 2, 3, 0)
                scores = np.concatenate([attention[:, use][:, :, aligned, i][None], lexical])
                if "length_only" in methods:
                    signs = np.asarray([[direction[dataset, seed, arm] for arm in ARMS] for seed in SEEDS])
                    length_scores = signs[:, :, None] * rows[str(fraction)].to_numpy()
                    scores = np.concatenate([scores, length_scores[None]])
                assert np.isfinite(scores).all()
                for group, auc, positives, negatives in assess(rows, scores, w, draws, fraction):
                    key = (dataset, test, group, str(fraction))
                    results[key] = auc
                    sizes[key] = (positives, negatives, 1)
        print(dataset, flush=True)
    windows = (("64–256 tokens", CUTS[:3]),) if args.fixed else (("10–30%", EARLY), ("50–90%", FRACTIONS[4:]))
    for dataset, test, group in sorted({k[:3] for k in results}):
        for endpoint, fractions in windows:
            keys = [(dataset, test, group, str(f)) for f in fractions]
            if all(k in results for k in keys):
                key = (dataset, test, group, endpoint)
                results[key] = np.mean([results[k] for k in keys], axis=0)
                sizes[key] = tuple(np.min([sizes[k] for k in keys], axis=0))
        early, late = ((dataset, test, group, endpoint) for endpoint in ("10–30%", "50–90%"))
        if group == "all" and early in results and late in results:
            key = (dataset, test, group, "late minus early")
            results[key] = results[late] - results[early]
            sizes[key] = sizes[early]
        if group in ("quote_crosses_20_to_70", "quote_still_ahead_at_70"):
            start, end = ((dataset, test, group, fraction) for fraction in ("0.2", "0.7"))
            if start in results and end in results and sizes[start] == sizes[end]:
                key = (dataset, test, group, "70% minus 20%")
                results[key] = results[end] - results[start]
                sizes[key] = sizes[start]
    for test, group, endpoint in sorted({k[1:] for k in results}):
        parts = [k for k in results if k[1:] == (test, group, endpoint)]
        key = ("dataset_mean", test, group, endpoint)
        results[key] = np.mean([results[k] for k in parts], axis=0)
        counts = np.sum([sizes[k][:2] for k in parts], axis=0)
        sizes[key] = (*counts, len(parts))
    primary = ("dataset_mean", "broad", "all", windows[0][0])
    primary_draws = contrasts(results[primary], methods)
    names = [(f"attention_minus_{m}", "arm_mean") for m in CONTROLS if m in methods]
    family = np.stack([primary_draws[name] for name in names])
    scale = np.nanstd(family[:, 1:], ddof=1, axis=1)
    critical = np.nanquantile(np.nanmax(np.abs((family[:, 1:]-family[:, :1])/scale[:, None]), axis=0), .95)
    bounds = dict(zip(names, zip(family[:, 0]-critical*scale, family[:, 0]+critical*scale)))
    records = []
    for key, scores in results.items():
        dataset, test, group, endpoint = key
        for (contrast, arm), samples in contrasts(scores, methods).items():
            low, high = np.nanquantile(samples[1:], [.025, .975])
            by_family = bounds.get((contrast, arm), (np.nan, np.nan)) if key == primary else (np.nan, np.nan)
            n_unfaithful, n_faithful, n_datasets = sizes[key]
            records.append(dict(dataset=dataset, test=test, group=group, endpoint=endpoint,
                                contrast=contrast, arm=arm, estimate=samples[0], lo=low, hi=high,
                                adjusted_lo=by_family[0], adjusted_hi=by_family[1], n_unfaithful=n_unfaithful,
                                n_faithful=n_faithful, n_datasets=n_datasets))
    suffix = "_fixed" if args.fixed else "_pilot" if args.pilot else ""
    pd.DataFrame(records).to_csv(args.out / f"intervals{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
