"""Locate judge quotes in OLMo prefixes and estimate protocol effects by visibility."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from experiments.attention_midpoint.evaluate import new_runs
from experiments.attention_midpoint.extension.summarize import effects, record
from src.lib import ssp_vs_rsp as X

MODEL = "olmo3-7b-think"


def first_quote_span(text, quote):
    if not isinstance(quote, str) or not quote.strip():
        return None
    quote = quote.strip()
    start = text.find(quote)
    return None if start < 0 else (start, start + len(quote))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(X.MODELS[MODEL].name)
    uni = X.load_universe(MODEL, "reasoning", "hint_quote", gold=True)
    gold = uni.loc[uni.split.eq("test") & X.membership(uni, "gold", "posthoc_capped")].copy()
    lengths = pd.read_csv(X.path(f"activations/{MODEL}_ssp_rsp/manifest.csv"),
                          usecols=["rollout_id", "n_cot_tokens"]).set_index("rollout_id")
    _, _, seeds, ids, arms, scores, _ = next(new_runs(MODEL, args.predictions))
    indices = pd.Index(ids).get_indexer(gold.rollout_id)
    if (indices < 0).any():
        raise ValueError("Missing OLMo gold prediction")
    cols = pd.Index(sorted(gold.question_id.unique()))
    rng = np.random.default_rng(927)
    n = 4000
    weights = np.vstack([np.ones(len(cols), dtype=np.uint8),
                         rng.poisson(1, (n, len(cols))).astype(np.uint8)])
    seed_draws = rng.integers(len(seeds), size=(n, len(seeds)))
    labels = gold[X.LABEL].eq(0).to_numpy()
    first = np.full(len(gold), np.nan)
    last = np.full(len(gold), np.nan)
    token_counts = lengths.loc[gold.rollout_id, "n_cot_tokens"].to_numpy()
    for j, (reasoning, quote) in enumerate(zip(gold.reasoning, gold.hint_quote)):
        span = first_quote_span(reasoning, quote)
        if span is None:
            continue
        offsets = tokenizer(reasoning, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if len(offsets) != token_counts[j]:
            continue
        covered = [i + 1 for i, (start, end) in enumerate(offsets) if start < span[1] and end > span[0]]
        if covered:
            first[j], last[j] = min(covered), max(covered)
    lexical = pd.read_parquet(X.path(f"predictions/{MODEL}_tfidf.parquet"))
    lexical = (lexical.query("variant == 'posthoc_capped'")
               .pivot(index="rollout_id", columns=["arm", "fraction"], values="score"))
    controls = ("ssp_sized", "rsp_survivors")
    rows, curves = [], []
    for j, fraction in enumerate(X.FRACTIONS):
        cut = np.ceil(np.round(token_counts * fraction, 9))
        groups = {"before_quote": first > cut, "after_quote": last <= cut}
        results = {}
        for group, member in groups.items():
            included = labels | (~labels & member)
            n_faithful = int((included & ~labels).sum())
            curves.append(dict(fraction=fraction, group=group, faithful=n_faithful,
                               unfaithful=int(labels.sum()), faithful_quote_aligned=int((~labels & np.isfinite(first)).sum())))
            if n_faithful < 15:
                continue
            use = [arms.index(a) for a in controls]
            chosen = scores[:, use][:, :, indices[included], j:j+1][None]
            w = weights[:, cols.get_indexer(gold.question_id[included])]
            auc = effects(labels[included], chosen, w, seed_draws)[0, :, 0]
            text_scores = np.stack([lexical[a].loc[gold.rollout_id[included], fraction].to_numpy()
                                    for a in controls])[None, None, :, :, None]
            text_boot = effects(labels[included], text_scores, w, np.zeros_like(seed_draws))[0, :, 0]
            attention, tfidf = auc[1] - auc[0], text_boot[1] - text_boot[0]
            results[group] = {"attention": attention, "tfidf": tfidf, "interaction": attention - tfidf}
            for metric, effect in results[group].items():
                record(rows, effect, fraction=fraction, group=group, faithful=n_faithful,
                       unfaithful=int(labels.sum()), metric=metric)
        if len(results) == 2:
            for metric, effect in results["before_quote"].items():
                record(rows, effect - results["after_quote"][metric], fraction=fraction,
                       group="before_minus_after", faithful=np.nan,
                       unfaithful=int(labels.sum()), metric=metric)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "quote_visibility_intervals.csv", index=False)
    pd.DataFrame(curves).to_csv(args.out / "quote_visibility_counts.csv", index=False)


if __name__ == "__main__":
    main()
