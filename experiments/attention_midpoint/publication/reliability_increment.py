"""Does original reroll count add information about independent cue repeatability?"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiments.attention_midpoint.evaluate import MAIN_MODELS, auroc_draws
from experiments.attention_midpoint.publication.reliability import ratio
from src.lib import ssp_vs_rsp as X
from src.lib.paths import resolve_data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rr = pd.read_csv(resolve_data_path("${DATA_ROOT}/ursa/resample/question_reliance.csv"),
                     usecols=["rollout_id", "k_n", "k_to_hint_count"])
    numeric = ["baseline_stability", "baseline_hint_votes", "trace_token_len"]
    categorical = ["hint_style", "case", X.LABEL]
    models = {}
    prediction_rows = []
    for model in MAIN_MODELS:
        df = X.load_universe(model, "case", "dataset", *numeric, gold=True)
        keep = X.membership(df, "ssp_all", "posthoc_capped") & df.split.eq("test") & df.n_target.notna()
        df = df.loc[keep].merge(rr, on="rollout_id", validate="one_to_one")
        assert df.k_n.eq(4).all()
        df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
        df["trace_token_len"] = np.log1p(df.trace_token_len)
        df["confirmation"] = df.n_target.ge(9)
        for dataset in sorted(df.dataset.unique()):
            target = df.dataset.eq(dataset)
            for name, features in (("metadata", numeric), ("plus_rerolls", [*numeric, "k_to_hint_count"])):
                pre = ColumnTransformer([
                    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                    ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                              StandardScaler()), features),
                ])
                pipe = make_pipeline(pre, LogisticRegression(C=1, max_iter=1000))
                pipe.fit(df.loc[~target], df.loc[~target, "confirmation"])
                df.loc[target, name] = pipe.predict_proba(df.loc[target])[:, 1]
        models[model] = df
        prediction_rows.append(df[["rollout_id", "question_id", "dataset", "confirmation", "metadata", "plus_rerolls"]]
                               .assign(model=model))
    questions = pd.Index(sorted(set().union(*(set(d.question_id) for d in models.values()))))
    weights = np.vstack([np.ones(len(questions), dtype=np.uint8),
                         np.random.default_rng(44).poisson(1, (4000, len(questions))).astype(np.uint8)])
    cells, rows = {}, []
    for model, frame in models.items():
        for dataset, test in frame.groupby("dataset"):
            y = test.confirmation.to_numpy()
            w = weights[:, questions.get_indexer(test.question_id)]
            scores = {k: test[k].to_numpy() for k in ("metadata", "plus_rerolls")}
            aucs = {k: auroc_draws(y, score, w) for k, score in scores.items()}
            brier = {k: ratio(w @ np.square(score - y), w.sum(1)) for k, score in scores.items()}
            count = test.k_to_hint_count.to_numpy()
            rsp = count >= 3
            metadata = np.zeros(len(test), dtype=bool)
            stable = X.hash_rank(test.rollout_id, "matched-coverage").to_numpy()
            metadata[np.lexsort((stable, -scores["metadata"]))[:rsp.sum()]] = True
            precision = {k: ratio(w @ (selected & y), w @ selected)
                         for k, selected in (("metadata", metadata), ("rsp", rsp))}
            cells[model, dataset] = {"metadata_auc": aucs["metadata"], "reroll_auc": aucs["plus_rerolls"],
                                     "count_only_auc": auroc_draws(y, count, w),
                                     "auc_gain": aucs["plus_rerolls"] - aucs["metadata"],
                                     "brier_reduction": brier["metadata"] - brier["plus_rerolls"],
                                     "metadata_precision_at_matched_coverage": precision["metadata"],
                                     "rsp_precision_at_matched_coverage": precision["rsp"],
                                     "precision_gain_at_matched_coverage": precision["rsp"] - precision["metadata"]}
        subsets = [value for (m, _), value in cells.items() if m == model]
        cells[model, "dataset_mean"] = {k: np.mean([v[k] for v in subsets], axis=0) for k in subsets[0]}
    subsets = [cells[model, "dataset_mean"] for model in MAIN_MODELS]
    cells["model_mean", "dataset_mean"] = {k: np.mean([v[k] for v in subsets], axis=0) for k in subsets[0]}
    for (model, dataset), cell in cells.items():
        for metric, draws in cell.items():
            lo, hi = np.nanquantile(draws[1:], [0.025, 0.975])
            rows.append(dict(model=model, dataset=dataset, metric=metric,
                             estimate=draws[0], lo=lo, hi=hi))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "reliability_increment.csv", index=False)
    pd.concat(prediction_rows).to_parquet(args.out / "reliability_increment_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
