"""Train source-only token-sequence and early flat probes on archived OLMo traces."""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer
import torch
from torch import nn
import torch.nn.functional as F

from experiments.attention_midpoint.publication import fit_transfer as flat
from experiments.attention_midpoint.train import StandardizedProbe, transfer_cohorts
from src.lib import ssp_vs_rsp as X
from src.scripts.ssp_vs_rsp import train_attention as T

MODEL = "olmo3-7b-think"
FRACTIONS = X.FRACTIONS[:9]


class TextProbe(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 48, padding_idx=0)
        self.context = nn.Conv1d(48, 48, 5)
        self.pool = StandardizedProbe(48, num_classes=2, heads=4, aggregation="softmax")

    def forward(self, tokens, lengths):
        local = self.embed(tokens)
        context = self.context(F.pad(local.transpose(1, 2), (4, 0))).transpose(1, 2)
        features = local + F.gelu(context)
        return self.pool.pool(self.pool.Wq(features), self.pool.Wv(features), lengths)


def load(tokenizer_file):
    uni = X.load_universe(MODEL, "dataset", "dataset_split", "reasoning", "hint_quote", gold=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    encoded = tokenizer.encode_batch(uni.reasoning.tolist(), add_special_tokens=False)
    sequences = [np.asarray(e.ids, dtype=np.int32) + 1 for e in encoded]
    lengths = np.asarray([len(s) for s in sequences])
    manifest = pd.read_csv(X.path(f"activations/{MODEL}_ssp_rsp/manifest.csv"),
                           usecols=["rollout_id", "n_cot_tokens"]).set_index("rollout_id")
    np.testing.assert_array_equal(lengths, manifest.loc[uni.rollout_id, "n_cot_tokens"])
    cuts = np.asarray([X.prefix_lengths(n)[:len(FRACTIONS)] for n in lengths])
    starts, ends = np.full(len(uni), np.nan), np.full(len(uni), np.nan)
    for i, (trace, quote, entry) in enumerate(zip(uni.reasoning, uni.hint_quote, encoded)):
        if not isinstance(quote, str) or not quote.strip():
            continue
        quote = quote.strip()
        start = trace.find(quote)
        if start < 0:
            continue
        hit = [j + 1 for j, (a, b) in enumerate(entry.offsets) if a < start + len(quote) and b > start]
        if hit:
            starts[i], ends[i] = min(hit), max(hit)
    timeline = uni[["rollout_id", "question_id", "dataset", "split", "hint_style", X.LABEL]].copy()
    timeline["length"] = lengths
    timeline["quote_start"], timeline["quote_end"] = starts, ends
    for j, fraction in enumerate(FRACTIONS):
        timeline[str(fraction)] = cuts[:, j]
    return uni.drop(columns=["reasoning", "hint_quote"]), sequences, cuts, timeline


def batches(rows, lengths, rng=None):
    """Bucket prefixes using the activation probe's token and row budgets."""
    groups, pending = [], []
    for row in rows[np.argsort(lengths[rows], kind="stable")]:
        if pending and (len(pending) == T.MAX_BATCH_ROWS
                        or lengths[row] * (len(pending)+1) > T.MAX_BATCH_TOKENS):
            groups.append(pending)
            pending = []
        pending.append(row)
    if pending:
        groups.append(pending)
    if rng is not None:
        rng.shuffle(groups)
    return groups


def inputs(tokens, rows, lengths, device):
    size = int(lengths.max())
    batch = np.zeros((len(rows), size), dtype=np.int64)
    for row, dest, end in zip(rows, batch, lengths):
        dest[:end] = tokens[row][:end]
    return torch.as_tensor(batch, device=device), torch.as_tensor(lengths, device=device)


def score(model, tokens, cuts, rows, device):
    scores = np.full(len(cuts), np.nan)
    model.eval()
    with torch.no_grad():
        for batch in batches(rows, cuts):
            idx = np.asarray(batch)
            scores[idx] = model(*inputs(tokens, idx, cuts[idx], device)).softmax(-1)[:, 0].cpu()
    return scores


def train_text(tokens, cuts, lengths, y, train, val, target, seed, device, *,
               fixed_min=None, validation_index=4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_rows, val_rows, target_rows = map(np.flatnonzero, (train, val, target))
    used = np.unique(np.concatenate([tokens[i] for i in train_rows]))
    lut = np.zeros(max(t.max() for t in tokens) + 1, dtype=np.int32)
    lut[used] = np.arange(2, len(used)+2)
    encoded = [np.where(lut[t] == 0, 1, lut[t]) for t in tokens]
    model = TextProbe(len(used)+2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    weights = np.bincount(y[train], minlength=2)
    target_y = torch.as_tensor(y, device=device)
    class_weights = torch.as_tensor(weights.sum() / (2 * weights), dtype=torch.float32, device=device)
    best, stale, state = -np.inf, 0, None
    for epoch in range(14):
        model.train()
        lower = fixed_min if fixed_min else np.maximum(1, (lengths * T.MIN_PREFIX_FRAC).astype(int))
        prefixes = rng.integers(lower, lengths+1)
        for batch in batches(train_rows, prefixes, rng):
            idx = np.asarray(batch)
            opt.zero_grad(set_to_none=True)
            logits = model(*inputs(encoded, idx, prefixes[idx], device))
            loss = F.cross_entropy(logits, target_y[idx], weight=class_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), T.GRAD_CLIP)
            opt.step()
        validation = score(model, encoded, cuts[:, validation_index], val_rows, device)
        auc = X.auroc(y[val] == 0, validation[val])
        if auc > best + 1e-4:
            best, stale, state = auc, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= T.PATIENCE:
                break
    model.load_state_dict(state)
    return np.stack([score(model, encoded, c, target_rows, device)[target] for c in cuts.T], axis=1)


def groups(uni):
    train, val = (uni.split.eq(name).to_numpy() for name in ("train", "val"))
    ssp, gold = [X.membership(uni, arm, flat.VARIANT) for arm in ("ssp_all", "gold")]
    for dataset in sorted(uni.dataset.unique()):
        target = (uni.dataset.eq(dataset) & ((~uni.split.eq("test") & ssp) | gold)).to_numpy()
        for seed in flat.SEEDS:
            cohorts, source_ssp = transfer_cohorts(uni, dataset, seed)
            for arm in flat.ARMS:
                yield dataset, seed, arm, cohorts[arm].to_numpy() & train, val & source_ssp, target, train & source_ssp


def fit_flat(uni, out, jobs):
    texts = pd.read_parquet(X.path(f"features/{MODEL}_prefix_texts.parquet")).loc[
        uni.rollout_id, [str(f) for f in FRACTIONS[:4]]].to_numpy()
    blob = torch.load(X.path(f"features/{MODEL}_prefix_points.pt"), weights_only=True)
    alignment = pd.Index(blob["rollout_ids"]).get_indexer(uni.rollout_id)
    assert (alignment >= 0).all()
    states = blob["X"][alignment, :4].float().numpy()
    del blob
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**17,
                               alternate_sign=False, norm=None)
    chars = [hasher.transform(texts[:, j]) for j in range(4)]
    labels = uni[X.LABEL].to_numpy()
    keys = []
    flat.JOBS = []
    for dataset, seed, arm, train, val, target, norm in groups(uni):
        for j, f in enumerate(FRACTIONS[:4]):
            flat.JOBS.append((texts[:, j], chars[j], states[:, j], labels, train, val.to_numpy(),
                              target, norm.to_numpy()))
            keys.append((dataset, seed, arm, f, uni.rollout_id[target].to_numpy()))
    rows = []
    with flat.get_context("fork").Pool(jobs) as pool:
        for (text, state, _), (dataset, seed, arm, f, ids) in zip(pool.imap(flat.fit_task, range(len(keys))), keys):
            for method, scores in (("tfidf", text), ("last_token", state)):
                rows.append(pd.DataFrame(dict(dataset=dataset, seed=seed, arm=arm, fraction=f,
                                              rollout_id=ids, method=method, score=scores)))
    pd.concat(rows, ignore_index=True).to_parquet(out / "early_flat.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("text", "flat"), required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "flat":
        fit_flat(X.load_universe(MODEL, "dataset", "dataset_split", gold=True), args.out, args.jobs)
        return
    uni, tokens, cuts, timeline = load(args.tokenizer)
    timeline.to_parquet(args.out / "timeline.parquet", index=False)
    y = uni[X.LABEL].to_numpy().astype(int)
    rows = []
    for dataset, seed, arm, train, val, target, _ in groups(uni):
        predictions = train_text(tokens, cuts, timeline.length.to_numpy(), y, train, val.to_numpy(),
                                 target, seed, torch.device("cuda"))
        for j, f in enumerate(FRACTIONS):
            rows.append(pd.DataFrame(dict(dataset=dataset, seed=seed, arm=arm, fraction=f,
                                           rollout_id=uni.rollout_id[target].to_numpy(),
                                           method="text_attention", score=predictions[:, j])))
        print(dataset, seed, arm, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(args.out / "text_sequence.parquet", index=False)


if __name__ == "__main__":
    main()
