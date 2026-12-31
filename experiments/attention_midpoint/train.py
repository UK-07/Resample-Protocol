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

    def pool(self, scores, values, lengths, *, use_position=True):
        positions = torch.arange(scores.shape[1], device=scores.device)
        pad = positions >= lengths[:, None]
        if use_position and self.pos_slope is not None:
            scale = (lengths - 1).clamp(min=1).to(scores.dtype)
            relative = positions.to(scores.dtype) / scale[:, None]
            scores = scores + relative.unsqueeze(-1) * self.pos_slope
        values = values.unflatten(-1, (self.heads, self.num_classes))
        if self.aggregation == "rolling_max":
            return self._rolling_max(scores, values, lengths, pad) + self.bias
        attention = scores.masked_fill(pad.unsqueeze(-1), -torch.inf).softmax(dim=1)
        return torch.einsum("bth,bthc->bc", attention, values) + self.bias


def project(features, probes, normalizers=None):
    """Compute all query and value projections with one matrix multiplication."""
    weights = [weight for probe in probes for weight in (probe.Wq.weight, probe.Wv.weight)]
    widths = [weight.shape[0] for weight in weights]
    if normalizers is None:
        projected = F.linear(features, torch.cat(weights))
    else:
        scaled = [weight / std for weight, (_, std) in zip(weights, normalizers)]
        bias = torch.cat([-weight @ mean for weight, (mean, _) in zip(scaled, normalizers)])
        projected = F.linear(features, torch.cat(scaled), bias)
    parts = projected.split(widths, dim=-1)
    return zip(parts[::2], parts[1::2])


def cohorts(universe, seed, *, exact_dataset_match=False):
    variant = "posthoc_capped"
    ssp = X.membership(universe, "ssp_all", variant)
    survivors = X.membership(universe, "rsp_survivors", variant)
    raw_survivors = selection.mask("rsp_survivors", universe)
    raw_dropped = selection.mask("ssp_all", universe) & ~raw_survivors
    dropped = X.cap_post_hoc(universe, raw_dropped)
    strata = ["split", X.LABEL, "hint_style", "dataset_split"]
    if exact_dataset_match:
        strata.append("dataset")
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


def strict_ssp_cohorts(universe, ssp, rsp, seed):
    strata = ["split", "dataset", "dataset_split", "hint_style", X.LABEL]
    keys = [universe[c] for c in strata]
    quota = np.minimum(ssp.groupby(keys).transform("sum"), rsp.groupby(keys).transform("sum"))
    groups = {
        "ssp_sized": X._head(universe, ssp, strata, quota, f"strict_ssp|{seed}"),
        "rsp_survivors": X._head(universe, rsp, strata, quota, f"strict_rsp|{seed}"),
    }
    assert groups["ssp_sized"].groupby(keys).sum().equals(groups["rsp_survivors"].groupby(keys).sum())
    return groups


def transfer_cohorts(universe, dataset, seed):
    """Apply all cohort selection rules after removing the target dataset."""
    source = universe.loc[universe.dataset.ne(dataset)]
    ssp, rsp = [X.membership(source, arm, "posthoc_capped") for arm in ("ssp_all", "rsp_survivors")]
    matched = strict_ssp_cohorts(source, ssp, rsp, seed)
    return ({arm: mask.reindex(universe.index, fill_value=False) for arm, mask in matched.items()},
            ssp.reindex(universe.index, fill_value=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="olmo3-7b-think", choices=X.MODELS)
    parser.add_argument("--activation-root", type=Path, default=X.path("activations"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exact-dataset-match", action="store_true",
                        help="Train only matched survivors and drops using actual dataset identities.")
    parser.add_argument("--strict-ssp", action="store_true",
                        help="Match SSP/RSP by dataset and cue and score frozen-probe interventions.")
    parser.add_argument("--dataset-transfer", action="store_true",
                        help="Fit each strict arm with an entire dataset held out.")
    parser.add_argument("--fixed-token-prefixes", nargs="+", type=int,
                        help="Train dataset-transfer probes on a fixed token range and score those cuts.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    fixed = args.fixed_token_prefixes
    if fixed and (not args.dataset_transfer or fixed != sorted(set(fixed)) or fixed[0] < 1):
        parser.error("Fixed token prefixes must be positive, sorted, unique, and used with dataset transfer.")

    folder_name = f"{args.model}_ssp_rsp"
    backend = make_backend({"backend": "local", "local_dir": str(args.activation_root)})
    manifest, metadata = read_store_manifest(backend, folder_name)
    store = SequenceStore(backend, folder_name, manifest, metadata)
    manifest = manifest.set_index("rollout_id")
    universe = X.load_universe(args.model, "dataset_split", "dataset")
    if fixed:
        eligible = manifest.loc[universe.rollout_id, "n_cot_tokens"].to_numpy() >= fixed[-1]
        universe = universe.loc[eligible].reset_index(drop=True)
    ids = universe.rollout_id.tolist()
    lengths = manifest.loc[ids, "n_cot_tokens"].to_numpy(int)
    folder = args.activation_root / folder_name
    paths = [folder / store.file_of(r, X.MODELS[args.model].layer) for r in ids]
    missing = sorted({path for path in set(paths) if not path.is_file()})
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing sequence shards, including {missing[0]}")
    groups = cohorts(universe, args.seed, exact_dataset_match=args.exact_dataset_match)
    normalization_groups = groups
    if sum((args.strict_ssp, args.exact_dataset_match, args.dataset_transfer)) > 1:
        parser.error("Choose at most one matching experiment")
    experiment = "dataset_matched" if args.exact_dataset_match else "attention"
    if args.exact_dataset_match:
        groups = {arm: groups[arm] for arm in ("Sm", "Dm")}
    fit, val, test = (universe.split.eq(part).to_numpy() for part in ("train", "val", "test"))
    source_ssp = {}
    if args.strict_ssp:
        experiment = "strict_ssp"
        groups = strict_ssp_cohorts(universe, groups["ssp_all"], groups["rsp_survivors"], args.seed)
    if args.dataset_transfer:
        experiment = "fixed_token_transfer" if fixed else "dataset_transfer"
        groups = {}
        for dataset in sorted(universe.dataset.unique()):
            matched, source_ssp[dataset] = transfer_cohorts(universe, dataset, args.seed)
            groups.update({f"{dataset}|{arm}": mask for arm, mask in matched.items()})
        test = np.ones(len(universe), dtype=bool)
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
    norm_rows = np.flatnonzero(fit & np.logical_or.reduce(list(normalization_groups.values())))
    def stats(rows):
        norm_lengths = np.full_like(lengths, fixed[-1]) if fixed else lengths
        return tuple(tensor.to(device) for tensor in
                     T.token_stats(data, rows, norm_lengths, np.random.default_rng(X.SEED)))

    grid = [{"lr": 3e-4, "aggregation": "softmax"}] if args.dataset_transfer else T.HP_GRID
    units = [(arm, hp) for arm in groups for hp in grid]
    if args.dataset_transfer:
        by_dataset = {dataset: stats(np.flatnonzero(fit & mask))
                      for dataset, mask in source_ssp.items()}
        unit_stats = [by_dataset[name.split("|")[0]] for name, _ in units]
    else:
        mean, std = stats(norm_rows)
    train_masks = np.stack([fit & groups[arm] for arm, _ in units])
    val_masks = np.stack([val & groups[arm] for arm, _ in units])
    if args.strict_ssp or args.dataset_transfer:
        for k, (name, _) in enumerate(units):
            eligible = source_ssp[name.split("|")[0]] if args.dataset_transfer else normalization_groups["ssp_all"]
            val_masks[k] = val & eligible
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
        torch.manual_seed(args.seed * len(grid) + hp_index % len(grid))
        probe = StandardizedProbe(store.hidden, 2, aggregation=hp["aggregation"], **T.PROBE_KW).to(device)
        probes.append(probe)
        optimizers.append(torch.optim.AdamW(probe.parameters(), lr=hp["lr"], weight_decay=T.WEIGHT_DECAY))

    def normalize(batch):
        features = batch.to(device, non_blocking=True).float()
        return features if args.dataset_transfer else (features - mean) / std

    def project_units(features, indices):
        normalizers = ([unit_stats[k] for k in indices for _ in range(2)]
                       if args.dataset_transfer else None)
        return project(features, [probes[k] for k in indices], normalizers)

    @torch.no_grad()
    def predict(rows, indices, fractions):
        if fixed:
            prefix_lengths = np.broadcast_to(fractions, (len(lengths), len(fractions)))
        else:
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
            for k, (query, value) in zip(indices, project_units(features, indices)):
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
    for epoch in range(14 if args.dataset_transfer else T.EPOCHS):
        active = np.flatnonzero(stale < T.PATIENCE)
        if not len(active):
            break
        if fixed:
            prefixes = rng.integers(fixed[0], fixed[-1] + 1, size=len(lengths))
        else:
            prefixes = rng.integers(np.maximum(1, (lengths * T.MIN_PREFIX_FRAC).astype(int)), lengths + 1)
        for batch, features, seq_lengths in T.loader(data, fit_rows, prefixes, rng):
            features = normalize(features)
            seq_lengths = seq_lengths.to(device, non_blocking=True)
            gpu_batch = batch.to(device)
            used = active[train_masks[np.ix_(active, batch.numpy())].any(axis=1)]
            if not len(used):
                continue
            losses = []
            for k, (query, value) in zip(used, project_units(features, used)):
                w = weights[k, gpu_batch]
                logits = probes[k].pool(query, value, seq_lengths)
                losses.append((F.cross_entropy(logits, y_gpu[gpu_batch], reduction="none") * w).sum() / w.sum())
                optimizers[k].zero_grad(set_to_none=True)
            torch.stack(losses).sum().backward()
            for k in used:
                torch.nn.utils.clip_grad_norm_(probes[k].parameters(), T.GRAD_CLIP)
                optimizers[k].step()

        # Focus checkpoint and configuration selection on the specified endpoint.
        val_cut = fixed[len(fixed)//2] if fixed else 0.5
        scores = predict(np.flatnonzero(val_masks[active].any(axis=0)), active, [val_cut])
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
    scores = predict(np.flatnonzero(test), chosen, fixed or X.FRACTIONS)
    assert np.isfinite(scores[chosen][:, test]).all()
    args.out.mkdir(parents=True, exist_ok=True)
    intervention_data = {}
    if args.strict_ssp:
        from experiments.attention_midpoint.extension.interventions import CONDITIONS, scores_for_conditions

        fractions = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
        cuts = np.array([X.prefix_lengths(int(n))[3:9] for n in lengths])
        rows = np.flatnonzero(test)
        interventions = np.empty((len(CONDITIONS), len(chosen), len(ids), len(fractions)), dtype=np.float32)
        random_offsets = np.random.default_rng(8441).random((len(ids), len(fractions))).astype(np.float32)
        with torch.no_grad():
            for batch, features, _ in T.loader(data, rows, cuts.max(axis=1)):
                idx = batch.numpy()
                prefixes = torch.as_tensor(cuts[idx], device=device)
                offsets = torch.as_tensor(random_offsets[idx], device=device)
                projected = project(normalize(features), [probes[k] for k in chosen])
                for arm_index, (k, (query, value)) in enumerate(zip(chosen, projected)):
                    for j, end in enumerate(cuts[idx].max(axis=0)):
                        effect = scores_for_conditions(probes[k], query[:, :end], value[:, :end],
                                                       prefixes[:, j], offsets[:, j])
                        interventions[:, arm_index, idx, j] = effect.cpu().numpy()
        intact = interventions[0][:, test]
        np.testing.assert_allclose(intact, scores[chosen][:, test, 3:9], rtol=0, atol=0.005)
        intervention_data = dict(interventions=interventions[:, :, test], conditions=np.array(CONDITIONS),
                                 intervention_fractions=np.array(fractions))
    destination = args.out / f"{args.model}_{experiment}_s{args.seed}.npz"
    temporary = destination.with_suffix(".incomplete.npz")
    np.savez_compressed(temporary,
                        scores=scores[chosen][:, test], rollout_id=np.array(ids)[test],
                        units=np.array(list(groups)), val=best[chosen],
                        hp=np.array([k % len(grid) for k in chosen]),
                        prefixes=np.asarray(fixed or X.FRACTIONS), **intervention_data)
    temporary.replace(destination)


if __name__ == "__main__":
    main()
