"""Leave-one-dataset-out text, residual, and combined readouts."""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from experiments.attention_midpoint.evaluate import MAIN_MODELS
from experiments.attention_midpoint.train import transfer_cohorts
from src.lib import ssp_vs_rsp as X
from src.lib.text_features import VectorizerConfig, fit_vectorizer

FRACTIONS = X.FRACTIONS[4:9]
SEEDS = (301, 302, 303)
ARMS = ("ssp_sized", "rsp_survivors")
METHODS = ("text", "residual", "combined")
VARIANT = "posthoc_capped"
JOBS = []


def fit_scores(matrix, labels, validation_labels):
    train, validation, test = matrix
    best = None
    best_auc = -np.inf
    for c in (0.1, 1, 10):
        clf = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=500)
        clf.fit(train, labels)
        auc = X.auroc(validation_labels == 0, clf.predict_proba(validation)[:, 0])
        if auc > best_auc:
            best_auc, best = auc, clf
    return best.predict_proba(test)[:, 0]


def fit_task(index):
    text, chars, states, y, training, validation, test, source_normalization = JOBS[index]
    masks = (training, validation, test)
    word = fit_vectorizer(text[training], VectorizerConfig())
    counts = np.asarray(chars[training].getnnz(axis=0)).ravel()
    frequent = np.argsort(-counts, kind="stable")[:20_000]
    active = frequent[counts[frequent] >= 3]
    char_data = [chars[m][:, active] for m in masks]
    char = TfidfTransformer(sublinear_tf=True).fit(char_data[0])
    text_data = [sparse.hstack((word.transform(text[m]), char.transform(x)), format="csr") / np.sqrt(2)
                 for m, x in zip(masks, char_data)]
    scaler = StandardScaler().fit(states[source_normalization])
    state_data = [scaler.transform(states[m]) / np.sqrt(states.shape[1]) for m in masks]
    combined = [sparse.hstack((a, sparse.csr_matrix(b)), format="csr")
                for a, b in zip(text_data, state_data)]
    return [fit_scores(data, y[training], y[validation]) for data in (text_data, state_data, combined)]


def run_model(model, jobs):
    global JOBS
    uni = X.load_universe(model, "dataset", "dataset_split", gold=True)
    ssp = X.membership(uni, "ssp_all", VARIANT)
    gold = X.membership(uni, "gold", VARIANT)
    train, val = (uni.split.eq(part).to_numpy() for part in ("train", "val"))
    labels = uni[X.LABEL].to_numpy()
    texts = pd.read_parquet(X.path(f"features/{model}_prefix_texts.parquet"))
    texts = texts.loc[uni.rollout_id, [str(f) for f in FRACTIONS]].to_numpy()
    blob = torch.load(X.path(f"features/{model}_prefix_points.pt"), weights_only=True)
    alignment = pd.Index(blob["rollout_ids"]).get_indexer(uni.rollout_id)
    if (alignment < 0).any():
        raise ValueError(f"Missing cached features for {model}")
    features = blob["X"][alignment, 4:9].float().numpy()
    del blob
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**17,
                               alternate_sign=False, norm=None)
    chars = [hasher.transform(texts[:, j]) for j in range(len(FRACTIONS))]
    keys = []
    JOBS = []
    for dataset in sorted(uni.dataset.unique()):
        target = uni.dataset.eq(dataset).to_numpy()
        selection = target & ((~uni.split.eq("test") & ssp) | gold).to_numpy()
        for seed in SEEDS:
            cohorts, source_ssp = transfer_cohorts(uni, dataset, seed)
            validation = val & source_ssp.to_numpy()
            source_norm = train & source_ssp.to_numpy()
            assert not set(uni.question_id[selection]) & set(uni.question_id[source_norm | validation])
            for arm in ARMS:
                training = train & ~target & cohorts[arm].to_numpy()
                for j, fraction in enumerate(FRACTIONS):
                    JOBS.append((texts[:, j], chars[j], features[:, j], labels,
                                 training, validation, selection, source_norm))
                    keys.append((dataset, seed, arm, fraction, uni.rollout_id[selection].to_numpy()))
    predictions = []
    try:
        with get_context("fork").Pool(jobs) as pool:
            for i, (result, metadata) in enumerate(zip(pool.imap(fit_task, range(len(JOBS))), keys), 1):
                dataset, seed, arm, fraction, ids = metadata
                for method, scores in zip(METHODS, result):
                    predictions.append(pd.DataFrame(dict(model=model, dataset=dataset, seed=seed,
                                                         arm=arm, fraction=fraction, rollout_id=ids,
                                                         method=method, score=scores)))
                if i % 20 == 0:
                    print(f"{model}: {i}/{len(JOBS)} training groups", flush=True)
    finally:
        JOBS = []
    return pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MAIN_MODELS, nargs="+", default=MAIN_MODELS)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for model in args.model:
        destination = args.out / f"transfer_{model}.parquet"
        partial = destination.with_suffix(".incomplete.parquet")
        run_model(model, args.jobs).to_parquet(partial, index=False)
        partial.replace(destination)


if __name__ == "__main__":
    main()
