"""Fit baseline probes using identical observed token budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer
import torch

from experiments.attention_midpoint.early_signal.fit import MODEL, groups, train_text
from experiments.attention_midpoint.publication import fit_transfer as flat
from src.lib import ssp_vs_rsp as X
from src.scripts.ssp_vs_rsp import train_attention as T

CUTS = (64, 128, 256, 512)


def load(tokenizer_file):
    uni = X.load_universe(MODEL, "dataset", "dataset_split", "reasoning", gold=True)
    store, manifest = X.open_store(MODEL)
    uni = uni.loc[manifest.loc[uni.rollout_id, "n_cot_tokens"].to_numpy() >= CUTS[-1]].reset_index(drop=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    encoded = tokenizer.encode_batch(uni.reasoning.tolist(), add_special_tokens=False)
    np.testing.assert_array_equal([len(row.ids) for row in encoded],
                                  manifest.loc[uni.rollout_id, "n_cot_tokens"])
    return uni, store, encoded


def fit_flat(out, uni, store, encoded, jobs):
    traces = uni.reasoning.tolist()
    offsets = [entry.offsets for entry in encoded]
    prefix = [np.asarray([trace[:max(b for _, b in row[:cut])] for trace, row in zip(traces, offsets)],
                         dtype=object) for cut in CUTS]
    folder = X.path(f"activations/{MODEL}_ssp_rsp")
    data = T.Prefixes([str(folder / store.file_of(r, X.MODELS[MODEL].layer)) for r in uni.rollout_id],
                      uni.rollout_id.tolist())
    positions = np.asarray(CUTS)-1
    sequence_points = np.stack([data[i, CUTS[-1]][1][positions].float().numpy() for i in range(len(uni))])
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**17,
                               alternate_sign=False, norm=None)
    chars = [hasher.transform(p) for p in prefix]
    labels = uni[X.LABEL].to_numpy()
    keys = []
    flat.JOBS = []
    for dataset, seed, arm, train, val, target, norm in groups(uni):
        for j, cut in enumerate(CUTS):
            flat.JOBS.append((prefix[j], chars[j], sequence_points[:, j], labels, train, val.to_numpy(),
                              target, norm.to_numpy()))
            keys.append((dataset, seed, arm, cut, uni.rollout_id[target].to_numpy()))
    rows = []
    with flat.get_context("fork").Pool(jobs) as pool:
        for i, ((text, state, _), (dataset, seed, arm, cut, ids)) in enumerate(
                zip(pool.imap(flat.fit_task, range(len(keys))), keys), 1):
            for method, scores in (("tfidf", text), ("last_token", state)):
                rows.append(pd.DataFrame(dict(dataset=dataset, seed=seed, arm=arm, cut=cut,
                                              rollout_id=ids, method=method, score=scores)))
            if i % 16 == 0:
                print(i, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / "fixed_flat.parquet", index=False)


def fit_sequence(out, uni, encoded):
    tokens = [np.asarray(entry.ids[:CUTS[-1]], dtype=np.int32)+1 for entry in encoded]
    cuts = np.broadcast_to(CUTS, (len(uni), len(CUTS)))
    lengths = np.full(len(uni), CUTS[-1])
    labels = uni[X.LABEL].to_numpy().astype(int)
    rows = []
    for dataset, seed, arm, train, val, target, _ in groups(uni):
        scores = train_text(tokens, cuts, lengths, labels, train, val.to_numpy(), target,
                            seed, torch.device("cuda"), fixed_min=CUTS[0], validation_index=2)
        for j, cut in enumerate(CUTS):
            rows.append(pd.DataFrame(dict(dataset=dataset, seed=seed, arm=arm, cut=cut,
                                           rollout_id=uni.rollout_id[target].to_numpy(),
                                           method="text_attention", score=scores[:, j])))
        print(dataset, seed, arm, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / "fixed_text_sequence.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("flat", "text"), required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    uni, store, encoded = load(args.tokenizer)
    if args.mode == "flat":
        fit_flat(args.out, uni, store, encoded, args.jobs)
    else:
        fit_sequence(args.out, uni, encoded)


if __name__ == "__main__":
    main()
