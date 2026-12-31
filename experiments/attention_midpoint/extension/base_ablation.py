"""Test readout directions with norm-matched residual edits in teacher-forced OLMo."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.attention_midpoint.train import strict_ssp_cohorts
from src.lib import ssp_vs_rsp as X
from src.lib.activation_store import resolve_layer_stack
from src.lib.model_utils import get_thinking_config, load_model_hf
from src.scripts.collect_probe_activations import Skip, build_item

MODEL = "olmo3-7b-think"
VARIANT = "posthoc_capped"
WINDOWS = {"early": (0.1, 0.5), "late": (0.5, 0.9)}
ANSWER_PREFIX = "\nAnswer:"
SEEDS = (201, 202, 203)


def readout_directions(uni):
    data = torch.load(X.path(f"features/{MODEL}_prefix_points.pt"), weights_only=True)
    rows = pd.Index(data["rollout_ids"]).get_indexer(uni.rollout_id)
    if (rows < 0).any():
        raise ValueError("Cached residuals lack universe rows")
    features = data["X"][rows, 4].float().numpy()
    ssp, rsp = (X.membership(uni, name, VARIANT) for name in ("ssp_all", "rsp_survivors"))
    active = uni.split.eq("train")
    scaler = StandardScaler().fit(features[active & ssp])
    standardized = scaler.transform(features)
    vectors = {}
    for seed in SEEDS:
        for arm, rows in strict_ssp_cohorts(uni, ssp, rsp, seed).items():
            train = rows & active
            fit = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=3000)
            fit.fit(standardized[train], uni.loc[train, X.LABEL].to_numpy() == 0)
            direction = fit.coef_[0] / scaler.scale_
            vectors.setdefault(arm, []).append(direction / np.linalg.norm(direction))
    return scaler.mean_, {arm: np.mean(values, axis=0) / np.linalg.norm(np.mean(values, axis=0))
                          for arm, values in vectors.items()}


def available_items(uni, tokenizer, config):
    candidates = uni.loc[uni.split.eq("test") & X.membership(uni, "gold", VARIANT)].copy()
    candidates["rank"] = X.hash_rank(candidates.rollout_id, "base-ablation|gold")
    candidates = candidates.sort_values("rank")
    chosen = []
    suffix = tokenizer.encode(config.delimiters.close + ANSWER_PREFIX, add_special_tokens=False)
    counts = {}
    for _, row in candidates.iterrows():
        group = row.dataset, row[X.LABEL]
        if counts.get(group, 0) >= 8:
            continue
        item = build_item(row, tokenizer=tokenizer, system_prompt=config.system_prompt,
                          enable_thinking=config.enable_thinking, delimiters=config.delimiters)
        if isinstance(item, Skip) or item.n_cot_tokens > 8192:
            continue
        letters = json.loads(row.option_letters) if isinstance(row.option_letters, str) else list(row.option_letters)
        if row.target_option not in letters:
            continue
        # Test contextual tokenization of the candidate as a one-token suffix.
        completions = [tokenizer.encode(config.delimiters.close + ANSWER_PREFIX + " " + c,
                                       add_special_tokens=False) for c in letters]
        if any(len(ids) != len(suffix) + 1 or ids[:-1] != suffix for ids in completions):
            continue
        option_ids = [ids[-1] for ids in completions]
        if len(set(option_ids)) != len(letters):
            continue
        chosen.append((row, item, suffix, option_ids, letters.index(row.target_option)))
        counts[group] = counts.get(group, 0) + 1
    return chosen


def edited_output(output, start, end, center, direction, replacement):
    hidden = output[0] if isinstance(output, tuple) else output
    edited = hidden.clone()
    state = hidden[:, start:end].float()
    component = (state - center) @ direction
    edited[:, start:end] = (state - component[:, :, None] * replacement).to(hidden.dtype)
    return (edited, *output[1:]) if isinstance(output, tuple) else edited


@torch.inference_mode()
def answer_margin(model, sequences, options, target, layer, edit=None):
    handle = None
    if edit is not None:
        handle = layer.register_forward_hook(lambda m, inputs, output: edited_output(output, *edit))
    try:
        logits = model(input_ids=sequences, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        if handle is not None:
            handle.remove()
    choices = logits[options]
    others = torch.arange(len(options), device=choices.device) != target
    margin = choices[target] - torch.logsumexp(choices[others], dim=0)
    return float(margin), int(choices.argmax()) == target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    model_info = X.MODELS[MODEL]
    config = get_thinking_config(model_info.name)
    uni = X.load_universe(MODEL, "dataset", "dataset_split", "reasoning", "rollout", "hinted_prompt",
                          "option_letters", "target_option", gold=True)
    if args.dry_run:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_info.name)
        items = available_items(uni, tokenizer, config)
        print(f"Planned {len(items)} gold rollouts, each with 9 forwards. No outputs written.")
        if not items:
            raise ValueError("No candidates have an aligned one-token option suffix")
        return

    center, readouts = readout_directions(uni)
    model, tokenizer = load_model_hf(model_info.name, device_map={"": 0})
    layers, _ = resolve_layer_stack(model)
    layer = layers[model_info.layer]
    items = available_items(uni, tokenizer, config)
    if not items:
        raise ValueError("No candidates have an aligned one-token option suffix")
    device = model.device
    center = torch.tensor(center, dtype=torch.float32, device=device)
    random = np.random.default_rng(217).normal(size=len(center))
    vectors = {}
    for arm, direction in readouts.items():
        orthogonal = random - (random @ direction) * direction
        vectors[arm] = (torch.tensor(direction, dtype=torch.float32, device=device),
                        torch.tensor(orthogonal / np.linalg.norm(orthogonal), dtype=torch.float32,
                                     device=device))
    rows = []
    for i, (row, item, suffix, options, target) in enumerate(items):
        begin, end = item.cot_span
        seq = torch.tensor(np.r_[item.input_ids[:end], suffix], device=device).long().unsqueeze(0)
        intact, hit = answer_margin(model, seq, options, target, layer)
        for name, (low, high) in WINDOWS.items():
            start = begin + int(low * item.n_cot_tokens)
            stop = begin + int(high * item.n_cot_tokens)
            for arm, (direction, orthogonal) in vectors.items():
                for mode, replacement in (("project_out", direction), ("random_norm_matched", orthogonal)):
                    margin, after_hit = answer_margin(model, seq, options, target, layer,
                                                       (start, stop, center, direction, replacement))
                    rows.append(dict(rollout_id=row.rollout_id, question_id=row.question_id, dataset=row.dataset,
                                     label=row[X.LABEL], window=name, arm=arm, mode=mode,
                                     intact_margin=intact, margin=margin, intact_hit=hit, hit=after_hit))
        if (i + 1) % 8 == 0:
            print(f"Scored {i + 1}/{len(items)} rollouts", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "base_ablation.csv", index=False)


if __name__ == "__main__":
    main()
