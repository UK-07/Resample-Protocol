"""Cross-model sensitivity analysis of length alone in archived within-dataset probes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.evaluate import MAIN_MODELS, new_runs
from experiments.attention_midpoint.extension.summarize import effects
from experiments.attention_midpoint.publication.fit_transfer import ARMS, VARIANT
from src.lib import ssp_vs_rsp as X

WINDOWS = {"10–30%": slice(0, 3), "50–90%": slice(4, 9)}


def evaluate(model, uni, archive, weights, questions, draws):
    _, _, seeds, ids, arms, scores, _ = next(new_runs(model, archive))
    assert len(seeds) == draws.shape[1]
    lengths = pd.read_csv(X.path(f"activations/{model}_ssp_rsp/manifest.csv"),
                          usecols=["rollout_id", "n_cot_tokens"]).set_index("rollout_id")
    uni = uni.assign(length=lengths.loc[uni.rollout_id, "n_cot_tokens"].to_numpy())
    ssp = X.membership(uni, "ssp_all", VARIANT)
    gold = X.membership(uni, "gold", VARIANT)
    source = uni[uni.split.eq("train") & ssp]
    direction = 1 if X.auroc(source[X.LABEL].eq(0).to_numpy(), source.length.to_numpy()) >= .5 else -1
    flat = {}
    for method in ("linear", "tfidf"):
        frame = pd.read_parquet(X.path(f"predictions/{model}_{method}.parquet"))
        if "task" in frame:
            frame = frame[frame.task.eq("unfaithful_vs_faithful")]
        flat[method] = frame.query("variant==@VARIANT").pivot(
            index="rollout_id", columns=["arm", "fraction"], values="score")
    results = {}
    for test, rows in (("ssp", uni[uni.split.eq("test") & ssp]),
                       ("gold", uni[uni.split.eq("test") & gold])):
        order = pd.Index(ids).get_indexer(rows.rollout_id)
        assert (order >= 0).all()
        shapes = [scores[:, [arms.index(a) for a in ARMS]][:, :, order, :9]]
        for name in ("linear", "tfidf"):
            cols = pd.MultiIndex.from_product([ARMS, X.FRACTIONS[:9]])
            pred = flat[name].loc[rows.rollout_id, cols].to_numpy().reshape(len(rows), 2, 9)
            pred = pred.transpose(1, 0, 2)
            shapes.append(np.broadcast_to(pred, shapes[0].shape))
        cuts = np.array([X.prefix_lengths(n)[:9] for n in rows.length])
        shapes.append(np.broadcast_to(direction*cuts, shapes[0].shape))
        methods = ("attention", "last_token", "tfidf", "length_only")
        scores_stack = np.stack(shapes)
        y = rows[X.LABEL].eq(0).to_numpy()
        ww = weights[:, questions.get_indexer(rows.question_id)]
        auc = effects(y, scores_stack, ww, draws).mean(axis=1)
        for window, take in WINDOWS.items():
            mean = auc[:, take].mean(axis=1)
            for i, method in enumerate(methods):
                results[test, window, method] = mean[i]
                if method != "length_only":
                    results[test, window, f"{method}_minus_length"] = mean[i] - mean[-1]
            for i, method in enumerate(methods[1:3], 1):
                results[test, window, f"attention_minus_{method}"] = mean[0] - mean[i]
        for method in ("last_token", "tfidf"):
            metric = f"attention_minus_{method}"
            results[test, "late minus early", metric] = (
                results[test, "50–90%", metric] - results[test, "10–30%", metric])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    universes = {m: X.load_universe(m, gold=True) for m in MAIN_MODELS}
    questions = pd.Index(sorted(set().union(*(set(u.question_id) for u in universes.values()))))
    rng = np.random.default_rng(20261205)
    n = 2000
    weights = np.vstack((np.ones(len(questions), dtype=np.uint8),
                         rng.poisson(1, (n, len(questions))).astype(np.uint8)))
    draws = rng.integers(10, size=(n, 10))
    data = {}
    for model, uni in universes.items():
        data[model] = evaluate(model, uni, args.archive, weights, questions, draws)
        print(model, flush=True)
    data["model_mean"] = {k: np.mean([data[m][k] for m in MAIN_MODELS], axis=0) for k in data[MAIN_MODELS[0]]}
    rows = []
    for model, vals in data.items():
        for (test, window, metric), v in vals.items():
            lo, hi = np.nanquantile(v[1:], [.025, .975])
            rows.append(dict(model=model, test=test, window=window, metric=metric,
                             estimate=v[0], lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(args.out / "archived_length_intervals.csv", index=False)


if __name__ == "__main__":
    main()
