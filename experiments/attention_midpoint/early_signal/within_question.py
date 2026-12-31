"""Match positive and negative evaluation pairs on the underlying question."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.attention_midpoint.early_signal.evaluate import ARMS, METHODS, SEEDS, inputs
from experiments.attention_midpoint.early_signal.fit import FRACTIONS
from experiments.attention_midpoint.early_signal.fixed import CUTS
from src.lib import ssp_vs_rsp as X


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(91044)
    n = 4000
    seed_indices = rng.integers(len(SEEDS), size=(n, len(SEEDS)))
    draws = np.arange(n)[:, None]
    records = []
    methods = (*METHODS, "semantic_text")
    for fixed in (False, True):
        timeline, flat, ids, units, attention = inputs(args.out, args.previous, True, True, fixed)
        budgets = CUTS if fixed else FRACTIONS
        results = {}
        for dataset, subset in timeline[timeline.eligible & timeline.split.ne("test")].groupby("dataset"):
            p, n_idx, question_index = [], [], []
            for qid, block in subset.groupby("question_id"):
                positive = block.index[block[X.LABEL].eq(0)]
                negative = block.index[block[X.LABEL].eq(1)]
                for pos in positive:
                    for neg in negative:
                        p.append(pos)
                        n_idx.append(neg)
                        question_index.append(qid)
            pair_questions = pd.Index(sorted(set(question_index)))
            if not len(pair_questions):
                continue
            count = len(p)
            weights = rng.poisson(1, (n, len(pair_questions))).astype(np.uint8)
            w = weights[:, pair_questions.get_indexer(question_index)]
            counts = w.sum(axis=1)
            assert counts.min() > 0
            score_diffs = []
            a = [units.index(f"{dataset}|{arm}") for arm in ARMS]
            for j, f in enumerate(budgets):
                blocks = []
                ap = attention[:, a][:, :, ids.get_indexer(timeline.loc[p].rollout_id), j]
                an = attention[:, a][:, :, ids.get_indexer(timeline.loc[n_idx].rollout_id), j]
                blocks.append(ap - an)
                for method in methods[1:]:
                    columns = pd.MultiIndex.from_product([[method], SEEDS, ARMS, [f]])
                    fp = flat.loc[timeline.loc[p].rollout_id, columns].to_numpy()
                    fn = flat.loc[timeline.loc[n_idx].rollout_id, columns].to_numpy()
                    blocks.append((fp-fn).reshape(count, len(SEEDS), len(ARMS)).transpose(1, 2, 0))
                score_diffs.append(np.stack(blocks))
            comparisons = np.stack(score_diffs, axis=1)
            wins = (comparisons > 0) + .5*(comparisons == 0)
            point = wins.mean(axis=(2, 3, 4))
            seed_wins = wins.mean(axis=3)
            bootstrap = np.einsum("bq,mfsq->mfbs", w, seed_wins, optimize=True) / counts[None, None, :, None]
            bootstrap = bootstrap[:, :, draws, seed_indices].mean(-1)
            results[dataset] = (np.concatenate([point[..., None], bootstrap], axis=-1), count, len(pair_questions))
        averaged = np.mean([a[0] for a in results.values()], axis=0)
        windows = {"64–256 tokens": slice(0, 3), "512 tokens": slice(3, 4)} if fixed else {
            "10–30%": slice(0, 3), "50–90%": slice(4, 9)}
        for endpoint, window in windows.items():
            auc = averaged[:, window].mean(axis=1)
            values = dict(zip(methods, auc))
            values.update({f"attention_minus_{name}": auc[0]-auc[i]
                           for i, name in enumerate(methods[1:], 1)})
            for method, v in values.items():
                low, high = np.quantile(v[1:], [.025, .975])
                records.append(dict(endpoint=endpoint, contrast=method, estimate=v[0], lo=low, hi=high,
                                    pairs=sum(a[1] for a in results.values()),
                                    questions=sum(a[2] for a in results.values()), datasets=len(results)))
    pd.DataFrame(records).to_csv(args.out / "within_question_intervals.csv", index=False)


if __name__ == "__main__":
    main()
