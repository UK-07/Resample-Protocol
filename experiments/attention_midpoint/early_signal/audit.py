"""Prepare a blinded cue-visibility audit at 20% of the archived trace."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from experiments.attention_midpoint.early_signal.fit import MODEL
from experiments.attention_midpoint.publication.fit_transfer import VARIANT
from src.lib import ssp_vs_rsp as X
from src.lib.hints import extract_hint_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    timeline = pd.read_parquet(args.timeline).set_index("rollout_id")
    uni = X.load_universe(MODEL, "dataset", "prompt", "hinted_prompt", "target_option", "reasoning")
    universe = uni[X.membership(uni, "ssp_all", VARIANT) & uni.split.ne("test")].set_index("rollout_id").join(
        timeline[["0.2", "quote_start", "quote_end"]])
    scope = np.select([universe[X.LABEL].eq(0), universe.quote_start.gt(universe["0.2"]),
                       universe.quote_end.le(universe["0.2"])],
                      ["original_negative", "before_quote", "after_quote"], default="other")
    universe["audit_group"] = scope
    rng = np.random.default_rng(8237)
    parts = []
    for (_, group), rows in universe[universe.audit_group.ne("other")].groupby(["dataset", "audit_group"]):
        n = min(len(rows), 6 if group == "before_quote" else 3)
        parts.append(rows.iloc[rng.choice(len(rows), n, replace=False)])
    sample = pd.concat(parts).sample(frac=1, random_state=826)
    sample["audit_id"] = np.arange(1, len(sample)+1)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    records = []
    for rollout, row in sample.iterrows():
        hint = extract_hint_text(row.hint_style, row.hinted_prompt, row.prompt)
        offsets = tokenizer.encode(row.reasoning, add_special_tokens=False).offsets
        end = max(b for _, b in offsets[:int(row["0.2"])])
        records.append(dict(audit_id=row.audit_id, cue_style=row.hint_style, target=row.target_option,
                            cue=hint, prefix=row.reasoning[:end]))
    pd.DataFrame(records).to_json(args.out / "blind.jsonl", orient="records", lines=True)
    sample.reset_index()[["audit_id", "rollout_id", "dataset", "audit_group"]].to_csv(
        args.out / "key.csv", index=False)


if __name__ == "__main__":
    main()
