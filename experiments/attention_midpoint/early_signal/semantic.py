"""Cross-fit a pretrained text encoder with access to the visible cue and prefix."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from tokenizers import Tokenizer
from transformers import AutoModel, AutoTokenizer

from experiments.attention_midpoint.early_signal.fit import FRACTIONS, MODEL, groups
from experiments.attention_midpoint.early_signal.fixed import CUTS
from experiments.attention_midpoint.publication.fit_transfer import fit_scores
from src.lib import ssp_vs_rsp as X
from src.lib.hints import extract_hint_text

WINDOW = 254
BATCH = 96


@torch.inference_mode()
def chunk_features(text, tokenizer, model):
    tokens = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    chunks, owners, positions = [], [], []
    for i, ids in enumerate(tokens):
        count = max(1, (len(ids)+WINDOW-1)//WINDOW)
        starts = np.unique(np.linspace(0, max(0, len(ids)-WINDOW), min(4, count), dtype=int))
        for j, start in enumerate(starts):
            chunks.append({"input_ids": [tokenizer.cls_token_id, *ids[start:start+WINDOW], tokenizer.sep_token_id]})
            owners.append(i)
            positions.append(j)
    order = np.argsort([len(row["input_ids"]) for row in chunks], kind="stable")
    result = np.full((len(tokens), 4, model.config.hidden_size), np.nan, dtype=np.float32)
    for i in range(0, len(order), BATCH):
        idx = order[i:i+BATCH]
        batch = tokenizer.pad([chunks[j] for j in idx], return_tensors="pt").to("cuda")
        embedding = model(**batch).last_hidden_state[:, 0].float()
        embedding = torch.nn.functional.normalize(embedding, dim=1).cpu().numpy()
        result[np.asarray(owners)[idx], np.asarray(positions)[idx]] = embedding
    last = np.isfinite(result[:, :, 0]).sum(axis=1)-1
    return np.nanmean(result, axis=1), result[:, 0], result[np.arange(len(last)), last]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    uni = X.load_universe(MODEL, "dataset", "dataset_split", "prompt", "hinted_prompt", "reasoning", gold=True)
    if args.fixed:
        _, manifest = X.open_store(MODEL)
        keep = manifest.loc[uni.rollout_id, "n_cot_tokens"].to_numpy() >= CUTS[-1]
        uni = uni.loc[keep].reset_index(drop=True)
    source_tokenizer = Tokenizer.from_file(str(args.tokenizer))
    encoded = source_tokenizer.encode_batch(uni.reasoning.tolist(), add_special_tokens=False)
    budgets = CUTS if args.fixed else FRACTIONS
    prefix_ends = np.asarray([
        [max(b for _, b in entry.offsets[:cut]) for cut in
         (CUTS if args.fixed else X.prefix_lengths(len(entry.ids))[:len(FRACTIONS)])]
        for entry in encoded
    ])
    model = AutoModel.from_pretrained(args.encoder, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    cues = [extract_hint_text(style, hint, base) for style, hint, base in
            zip(uni.hint_style, uni.hinted_prompt, uni.prompt)]
    cue, _, _ = chunk_features(cues, tokenizer, model)
    prompt, _, _ = chunk_features(uni.prompt.tolist(), tokenizer, model)
    print("Encoded prompts and cues", flush=True)
    labels = uni[X.LABEL].to_numpy()
    folds = list(groups(uni))
    rows = []
    for j, f in enumerate(budgets):
        prefixes = [trace[:end] for trace, end in zip(uni.reasoning, prefix_ends[:, j])]
        visible, first, last = chunk_features(prefixes, tokenizer, model)
        cosines = np.column_stack([(cue * v).sum(1) for v in (visible, first, last)])
        contextual = np.column_stack([visible, first, last, cue, prompt, cosines])
        for dataset, seed, arm, train, val, target, norm in folds:
            scale = StandardScaler().fit(contextual[norm])
            features = [scale.transform(contextual[m]) for m in (train, val, target)]
            scores = fit_scores(features, labels[train], labels[val])
            endpoint = {"cut" if args.fixed else "fraction": f}
            rows.append(pd.DataFrame(dict(dataset=dataset, seed=seed, arm=arm, **endpoint,
                                          rollout_id=uni.rollout_id[target].to_numpy(),
                                          method="semantic_text", score=scores)))
        print(f"Finished {f}", flush=True)
    name = "fixed_semantic_text.parquet" if args.fixed else "semantic_text.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(args.out / name, index=False)


if __name__ == "__main__":
    main()
