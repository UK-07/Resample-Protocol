"""Word and character TF-IDF on exact SSP/RSP cohorts and held-out datasets."""
import argparse
from pathlib import Path
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression

from experiments.attention_midpoint.evaluate import MAIN_MODELS
from experiments.attention_midpoint.train import strict_ssp_cohorts
from src.lib import ssp_vs_rsp as X
from src.lib.text_features import VectorizerConfig, fit_vectorizer
from src.scripts.ssp_vs_rsp.train_flat_probes import C_GRID

FRACTIONS = X.FRACTIONS[4:9]
SEEDS = (201, 202, 203)
VARIANT = "posthoc_capped"


def score(texts, labels, fit, validation, test, kind):
    if kind == "word":
        vectorizer = fit_vectorizer(texts[fit], VectorizerConfig())
        training, val, matched = [vectorizer.transform(texts[rows]) for rows in (fit, validation, test)]
    else:
        # Raw hashed n-gram counts need no corpus fit. Learn support and IDF only on train.
        counts = np.asarray(texts[fit].getnnz(axis=0)).ravel()
        frequent = np.argsort(-counts, kind="stable")[:20_000]
        support = frequent[counts[frequent] >= 3]
        tr, va, te = [texts[rows][:, support] for rows in (fit, validation, test)]
        vectorizer = TfidfTransformer(sublinear_tf=True).fit(tr)
        training, val, matched = [vectorizer.transform(data) for data in (tr, va, te)]
    best_score = -np.inf
    best = None
    for c in C_GRID["tfidf"]:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=500).fit(training, labels[fit])
        auc = X.auroc(labels[validation] == 0, clf.predict_proba(val)[:, 0])
        if auc > best_score:
            best, best_score = clf, auc
    return best.predict_proba(matched)[:, 0]


_FIT_INPUTS = ()


def _fit_index(i):
    return score(*_FIT_INPUTS[i])


def run_model(model, jobs):
    global _FIT_INPUTS
    uni = X.load_universe(model, "dataset", "dataset_split", gold=True)
    ssp, rsp = (X.membership(uni, arm, VARIANT) for arm in ("ssp_all", "rsp_survivors"))
    fit, val, test = (uni.split.eq(s).to_numpy() for s in ("train", "val", "test"))
    labels = uni[X.LABEL].to_numpy()
    is_gold = X.membership(uni, "gold", VARIANT).to_numpy()
    texts = pd.read_parquet(X.path(f"features/{model}_prefix_texts.parquet"))
    texts = texts.loc[uni.rollout_id, [str(f) for f in FRACTIONS]].to_numpy()
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**17,
                              alternate_sign=False, norm=None)
    char_counts = [hasher.transform(texts[:, j]) for j in range(len(FRACTIONS))]
    print(f"{model}: cached character counts", flush=True)
    datasets = [None] + sorted(uni.dataset.unique()) if model == "olmo3-7b-think" else [None]
    tasks, keys = [], []
    for dataset in datasets:
        source = (uni.dataset.ne(dataset).to_numpy() if dataset else np.ones(len(uni), dtype=bool))
        validation = val & source & ssp.to_numpy()
        prediction = test if dataset is None else test & ~source & is_gold
        if np.unique(labels[prediction]).size != 2:
            continue
        for seed in SEEDS:
            arms = strict_ssp_cohorts(uni, ssp, rsp, seed)
            for arm, membership in arms.items():
                training = fit & source & membership.to_numpy()
                for j, fraction in enumerate(FRACTIONS):
                    for kind, features in (("word", texts[:, j]), ("char", char_counts[j])):
                        tasks.append((features, labels, training, validation, prediction, kind))
                        keys.append((seed, dataset or "in_domain", arm, fraction, kind,
                                     uni.rollout_id[prediction].to_numpy()))
    # Fork read-only cached feature matrices so they are neither copied nor serialized per fit.
    _FIT_INPUTS = tasks
    outputs = []
    try:
        with get_context("fork").Pool(jobs) as pool:
            for out in pool.imap(_fit_index, range(len(tasks))):
                outputs.append(out)
                if len(outputs) % 20 == 0:
                    print(f"{model}: {len(outputs)}/{len(tasks)} fits", flush=True)
    finally:
        _FIT_INPUTS = ()
    print(f"{model}: {len(outputs)} fits", flush=True)
    return pd.concat([pd.DataFrame(dict(model=model, seed=seed, scope=scope, arm=arm,
                                       fraction=fraction, kind=kind, rollout_id=ids, score=preds))
                      for (seed, scope, arm, fraction, kind, ids), preds in zip(keys, outputs)],
                     ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for model in MAIN_MODELS:
        run_model(model, args.jobs).to_parquet(args.out / f"text_{model}.parquet", index=False)


if __name__ == "__main__":
    main()
