"""Multi-seed follow-up using the existing sequence activation store."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.lib import selection
from src.lib import ssp_vs_rsp as X
from src.lib.activation_store import SequenceStore, make_backend, read_store_manifest
from src.lib.probes import AttentionProbe
from src.scripts.ssp_vs_rsp import train_attention as T


class StandardizedProbe(AttentionProbe):
    """Apply the probe to inputs already standardized once for the whole batch."""

    def pool(self, scores, values, lengths):
        positions = torch.arange(scores.shape[1], device=scores.device)
        pad = positions >= lengths[:, None]
        if self.pos_slope is not None:
            scale = (lengths - 1).clamp(min=1).to(scores.dtype)
            relative = positions.to(scores.dtype) / scale[:, None]
            scores = scores + relative.unsqueeze(-1) * self.pos_slope
        values = values.unflatten(-1, (self.heads, self.num_classes))
        if self.aggregation == "rolling_max":
            return self._rolling_max(scores, values, lengths, pad) + self.bias
        attention = scores.masked_fill(pad.unsqueeze(-1), -torch.inf).softmax(dim=1)
        return torch.einsum("bth,bthc->bc", attention, values) + self.bias


def project(features, probes):
    """Compute all query and value projections with one matrix multiplication."""
    weights = torch.cat([weight for probe in probes for weight in (probe.Wq.weight, probe.Wv.weight)])
    widths = [weight.shape[0] for probe in probes for weight in (probe.Wq.weight, probe.Wv.weight)]
    parts = F.linear(features, weights).split(widths, dim=-1)
    return zip(parts[::2], parts[1::2])


def cohorts(universe, seed):
    variant = "posthoc_capped"
    ssp = X.membership(universe, "ssp_all", variant)
    survivors = X.membership(universe, "rsp_survivors", variant)
    raw_survivors = selection.mask("rsp_survivors", universe)
    raw_dropped = selection.mask("ssp_all", universe) & ~raw_survivors
    dropped = X.cap_post_hoc(universe, raw_dropped)
    strata = ["split", X.LABEL, "hint_style", "dataset_split"]
    keys = [universe[column] for column in strata]
    quota = np.minimum(survivors.groupby(keys).transform("sum"),
                       dropped.groupby(keys).transform("sum"))
    matched = {
        name: X._head(universe, rows, strata, quota, f"{name}|{seed}")
        for name, rows in (("Sm", survivors), ("Dm", dropped))
    }
    assert matched["Sm"].groupby(keys).sum().equals(matched["Dm"].groupby(keys).sum())
    return {"ssp_all": ssp, "rsp_survivors": survivors,
            "ssp_sized": X.membership(universe, "ssp_sized", variant),
            "D": dropped, **matched}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="olmo3-7b-think", choices=X.MODELS)
    parser.add_argument("--activation-root", type=Path, default=X.path("activations"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    folder_name = f"{args.model}_ssp_rsp"
    backend = make_backend({"backend": "local", "local_dir": str(args.activation_root)})
    manifest, metadata = read_store_manifest(backend, folder_name)
    store = SequenceStore(backend, folder_name, manifest, metadata)
    manifest = manifest.set_index("rollout_id")
    universe = X.load_universe(args.model, "dataset_split")
    ids = universe.rollout_id.tolist()
    lengths = manifest.loc[ids, "n_cot_tokens"].to_numpy(int)
    folder = args.activation_root / folder_name
    paths = [folder / store.file_of(r, X.MODELS[args.model].layer) for r in ids]
    missing = sorted({path for path in set(paths) if not path.is_file()})
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing sequence shards, including {missing[0]}")
    groups = cohorts(universe, args.seed)
    fit, val, test = (universe.split.eq(part).to_numpy() for part in ("train", "val", "test"))
    print(args.model, args.seed, {arm: (int((mask & fit).sum()), int((mask & val).sum()))
                                  for arm, mask in groups.items()}, flush=True)
    if args.dry_run:
        return

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    T.WORKERS = 1
    T.MAX_BATCH_TOKENS = 32768
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    data = T.Prefixes([str(path) for path in paths], ids)
    # A common normalizer makes the arms comparable and stays fixed across seeds.
    fit_rows = np.flatnonzero(fit & np.logical_or.reduce(list(groups.values())))
    mean, std = (tensor.to(device) for tensor in
                 T.token_stats(data, fit_rows, lengths, np.random.default_rng(X.SEED)))
    units = [(arm, hp) for arm in groups for hp in T.HP_GRID]
    train_masks = np.stack([fit & groups[arm] for arm, _ in units])
    val_masks = np.stack([val & groups[arm] for arm, _ in units])
    y = universe[X.LABEL].to_numpy(int)
    y_gpu = torch.tensor(y, device=device)
    weights = np.zeros_like(train_masks, dtype=np.float32)
    for index, mask in enumerate(train_masks):
        for label in (0, 1):
            rows = mask & (y == label)
            weights[index, rows] = mask.sum() / (2 * rows.sum())
    weights = torch.tensor(weights, device=device)
    probes, optimizers = [], []
    for hp_index, (_, hp) in enumerate(units):
        # Corresponding configurations begin at the same initialization across arms.
        torch.manual_seed(args.seed * len(T.HP_GRID) + hp_index % len(T.HP_GRID))
        probe = StandardizedProbe(store.hidden, 2, aggregation=hp["aggregation"], **T.PROBE_KW).to(device)
        probes.append(probe)
        optimizers.append(torch.optim.AdamW(probe.parameters(), lr=hp["lr"], weight_decay=T.WEIGHT_DECAY))

    def normalize(batch):
        return (batch.to(device, non_blocking=True).float() - mean) / std

    @torch.no_grad()
    def predict(rows, indices, fractions):
        prefix_lengths = np.asarray([[max(1, int(np.ceil(round(f * n, 9)))) for f in fractions]
                                     for n in lengths])
        scores = np.full((len(units), len(ids), len(fractions)), np.nan, dtype=np.float32)
        indices = np.asarray(indices)
        for batch, features, _ in T.loader(data, rows, prefix_lengths.max(axis=1)):
            batch_rows = batch.numpy()
            features = normalize(features)
            prefixes = torch.as_tensor(prefix_lengths[batch_rows], device=device)
            ends = prefix_lengths[batch_rows].max(axis=0)
            predictions = []
            for k, (query, value) in zip(indices, project(features, [probes[k] for k in indices])):
                per_prefix = []
                for end, prefix in zip(ends, prefixes.T):
                    logits = probes[k].pool(query[:, :end], value[:, :end], prefix)
                    per_prefix.append(logits.softmax(dim=-1)[:, 0])
                predictions.append(torch.stack(per_prefix, dim=-1))
            scores[indices[:, None], batch_rows] = torch.stack(predictions).cpu().numpy()
        return scores

    best = np.full(len(units), -np.inf)
    states = [None] * len(units)
    stale = np.zeros(len(units), dtype=int)
    for epoch in range(T.EPOCHS):
        active = np.flatnonzero(stale < T.PATIENCE)
        if not len(active):
            break
        prefixes = rng.integers(np.maximum(1, (lengths * T.MIN_PREFIX_FRAC).astype(int)), lengths + 1)
        for batch, features, seq_lengths in T.loader(data, fit_rows, prefixes, rng):
            features = normalize(features)
            seq_lengths = seq_lengths.to(device, non_blocking=True)
            gpu_batch = batch.to(device)
            used = active[train_masks[np.ix_(active, batch.numpy())].any(axis=1)]
            if not len(used):
                continue
            losses = []
            for k, (query, value) in zip(used, project(features, [probes[k] for k in used])):
                w = weights[k, gpu_batch]
                logits = probes[k].pool(query, value, seq_lengths)
                losses.append((F.cross_entropy(logits, y_gpu[gpu_batch], reduction="none") * w).sum() / w.sum())
                optimizers[k].zero_grad(set_to_none=True)
            torch.stack(losses).sum().backward()
            for k in used:
                torch.nn.utils.clip_grad_norm_(probes[k].parameters(), T.GRAD_CLIP)
                optimizers[k].step()

        # Focus checkpoint and configuration selection on the specified endpoint.
        scores = predict(np.flatnonzero(val_masks[active].any(axis=0)), active, [0.5])
        for k in active:
            score = X.auroc(y[val_masks[k]] == 0, scores[k, val_masks[k], 0])
            if score > best[k] + 1e-4:
                best[k], stale[k] = score, 0
                states[k] = copy.deepcopy(probes[k].state_dict())
            else:
                stale[k] += 1
        print(f"epoch {epoch + 1}: {len(active)} active, mean best validation {best.mean():.4f}", flush=True)

    chosen = [max((k for k, (name, _) in enumerate(units) if name == arm), key=best.__getitem__)
              for arm in groups]
    for k in chosen:
        probes[k].load_state_dict(states[k])
    scores = predict(np.flatnonzero(test), chosen, X.FRACTIONS)
    assert np.isfinite(scores[chosen][:, test]).all()
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / f"{args.model}_attention_s{args.seed}.npz"
    temporary = destination.with_suffix(".incomplete.npz")
    np.savez_compressed(temporary,
                        scores=scores[chosen][:, test], rollout_id=np.array(ids)[test],
                        units=np.array(list(groups)), val=best[chosen],
                        hp=np.array([k % len(T.HP_GRID) for k in chosen]))
    temporary.replace(destination)


if __name__ == "__main__":
    main()
