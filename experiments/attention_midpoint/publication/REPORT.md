# Cue-answer repeatability and transfer of faithfulness probes

For the follow-up on probe readouts and matched token budgets, see [the early-signal study](../early_signal/REPORT.md).

## Study question

Does the original four-reroll procedure identify examples that repeat when sampled again, beyond what can be inferred from a single cued switch and metadata? Does training on those retained examples improve downstream probe performance when the target dataset is held out?

The analysis uses archived CueBall rollouts, judges, rerolls, prefix features, and OLMo sequence activations. The protocol was written down before examining the new transfer outcomes. All evaluations are retrospective. The dataset transfer test uses original train and validation examples in the held-out dataset as evaluation rows for the first time in this series. Those rows supply no training, validation, normalization, or cohort-selection information to their fold. The earlier gold examples are a secondary transfer holdout.

## Independent rerolls validate the curation criterion

The archived report first described the confirmation gap. The analysis here adds paired uncertainty, the retention–recall curve, and a matched-coverage metadata baseline. The confirmation bank contains 1,096 test rollouts selected by original verbalization label, cue style, and dataset. Within this bank, examples were confirmed if they chose the cued answer in at least nine out of twelve independent rerolls. The selection criterion uses the original four rerolls. Figures and intervals average Qwen3-8B, Nemotron-Nano-9B-v2, and OLMo-3-7B-Think equally and resample paired questions jointly across models. Precision is the fraction of retained examples confirmed by the independent rerolls. Recall is the fraction of independently confirmed examples retained.

| Minimum cue-answer count in four rerolls | Retention, % | Confirmation precision, % | Confirmation recall, % |
|---|---:|---:|---:|
| 0, eligible SSP pool | 100.0 | 61.5 [58.1, 64.8] | 100.0 |
| 1 | 92.8 [91.1, 94.3] | 66.1 [62.6, 69.2] | 100.0 |
| 2 | 82.2 [79.7, 84.5] | 73.0 [69.8, 76.0] | 98.2 [97.0, 99.2] |
| **3, RSP rule** | **67.8 [64.7, 70.7]** | **81.8 [78.8, 84.7]** | **90.5 [88.2, 92.6]** |
| 4 | 48.7 [45.0, 52.0] | 91.0 [88.5, 93.4] | 71.2 [67.4, 74.9] |

At RSP's three-of-four cutoff, the paired precision gain was **+20.4 percentage points** [18.0, 23.0]. The filter removed 67.5% [62.7, 72.5] of examples that failed independent confirmation. The cue-answer fraction in the independent rerolls averaged 72.8% in eligible SSP and 86.1% among retained RSP examples. Results are conditional on the archived sample and this independent confirmation policy. Because the bank was sampled by judge label, these precisions estimate performance in that bank. Recurrence under the cued prompt is the measured endpoint.

![Independent reroll precision, recall, and retention by cutoff](results/reliability_tradeoff.png)

## Verbalization-label stability

I also measured agreement between the original judge label and the labels of the original cue-answer rerolls. The analysis required at least two binary judged rerolls per example and standardized to overlap strata defined by dataset, source split, cue style, case, and original label. It weights each stratum by the smaller group size and then averages the three models. Conditional agreement was 72.9% for survivors and 78.5% for drops, a difference of **−5.6 points [−11.9, +2.3]**. Agreement reflects the archived judge and a selected set of cue-answer rerolls. The independent confirmation gain therefore supports a claim about answer repeatability, while this comparison provides limited evidence on consistency of the verbalization label.

## Reroll count adds information beyond one-shot metadata

A logistic predictor trained on the other three datasets first used cue style, case, verbalization label, trace length, and archived baseline vote fields. A second predictor also used the number of cue answers among the original four rerolls. The target was nine-of-twelve confirmation. Averaging each held-out dataset equally and then each model equally gave the following results.

| Predictor or comparison | AUROC |
|---|---:|
| Metadata only | 0.759 [0.724, 0.795] |
| Reroll count alone | 0.875 [0.850, 0.900] |
| Metadata plus reroll count | 0.901 [0.879, 0.924] |
| Paired gain from adding reroll count | **+0.142 [+0.111, +0.176]** |

The Brier score fell by 0.079 [0.064, 0.096]. As an operating-point check, I retained the same number of examples within each target dataset using either the three-of-four rule or the metadata-only score. The metadata quota used only the RSP retained count. RSP yielded **82.9%** confirmation precision versus **75.4%** for metadata, a matched-coverage advantage of **+7.5 points [+4.5, +10.6]**. These operating-point numbers weight datasets equally. The earlier threshold table weights examples within each model, so its precision differs slightly.

## Held-out dataset transfer

The target datasets were CommonsenseQA, GPQA, MedQA, and MMLU-Pro. Within each fold, the RSP and SSP training arms used equal numbers of examples and matched the actual dataset, source split, experiment split, cue style, and original judge label. Each fold used three paired training runs and common source validation. The broad endpoint uses eligible SSP examples in the target dataset's original training and validation partitions. The secondary endpoint uses target gold-test examples. Both are out of dataset with respect to training.

The flat probe comparison includes word and character TF-IDF, last-token residual states, and their concatenation. OLMo is the only model with full cached sequences available for this analysis. For OLMo we also fit a four-head attention probe using the same fold and seed assignments. The primary endpoint averages AUROC at 50%, 60%, 70%, 80%, and 90% of the trace, weighting datasets equally. The pooled flat results also weight models equally. Intervals use 4,000 paired bootstrap replicates over questions and training seeds. The four prespecified transfer contrasts receive a simultaneous adjustment. Per-prefix and secondary gold intervals are pointwise. This inference conditions on the archived datasets, model checkpoints, and judge pipeline.

The broad endpoint contains 6,947 model–rollout pairs across the three models, including 2,644 for OLMo. The gold endpoint contains 646 pairs, including 230 for OLMo.

| Contrast at 50–90% of CoT | Broad estimate | Broad 95% interval | Gold estimate | Gold 95% interval |
|---|---:|---:|---:|---:|
| Word + character TF-IDF, RSP − SSP | −0.0014 | [−0.0048, +0.0019] | +0.0024 | [−0.0108, +0.0161] |
| Last-token residual, RSP − SSP | −0.0018 | [−0.0052, +0.0016] | −0.0047 | [−0.0152, +0.0069] |
| Combined text and residual, RSP − SSP | −0.0025 | [−0.0051, +0.0002] | −0.0005 | [−0.0109, +0.0101] |
| Residual gain minus text gain | −0.0004 | [−0.0060, +0.0053] adjusted | −0.0071 | [−0.0239, +0.0112] |
| Combined gain minus text gain | −0.0011 | [−0.0039, +0.0017] adjusted | −0.0029 | [−0.0140, +0.0082] |
| OLMo attention, RSP − SSP | −0.0004 | [−0.0102, +0.0094] adjusted | −0.0170 | [−0.0741, +0.0248] |
| OLMo attention gain minus text gain | +0.0001 | [−0.0127, +0.0129] adjusted | −0.0268 | [−0.0851, +0.0205] |

At the exact midpoint, the OLMo attention gain on broad transfer was −0.0043 [−0.0145, +0.0080] and its interaction with text was −0.0024 [−0.0148, +0.0109], both pointwise. The late-window result excludes a mean +0.01 AUROC improvement for this OLMo configuration on these broad transfer folds. The gold transfer intervals have room for modest gains or losses. The earlier three-model within-dataset gold gain was +0.018 with an adjusted interval of [+0.002, +0.034]. The gain is conditional on the earlier population and training design, and the transfer experiment supplies a boundary on how far to generalize it.

![Held-out OLMo attention AUROC by prefix, with pointwise 95% intervals](results/transfer_attention_auroc.png)

The exploratory feature comparison found that appending last-token residual states to the lexical features reduced broad-transfer AUROC by **0.0154** [0.0118, 0.0189] in the SSP arm and **0.0165** [0.0125, 0.0205] in the RSP arm. In OLMo, the sequence attention probe averaged 0.912 in both arms, compared with 0.874 for the lexical readout. The paired attention-minus-text differences were **+0.0379** [+0.0227, +0.0520] for SSP and **+0.0380** [+0.0248, +0.0511] for RSP. These exploratory intervals are pointwise. Attention and TF-IDF differ in both feature access and readout architecture.

## Manuscript recommendation

Lead with the precision–coverage tradeoff and the comparison at matched coverage against the one-shot metadata baseline. The archived report already showed a confirmation gap. The new analysis quantifies its uncertainty and establishes incremental prediction on held-out datasets despite a strong metadata comparator. Present the reading of internal states as a secondary finding and the cross-dataset protocol comparison as its boundary. The evidence for attention over TF-IDF concerns these concrete readouts. The probes and judges measure verbalization, and the confirmation bank measures repeatability of the cued answer under a fixed prompt.

The [mechanistic follow-up](../extension/REPORT.md) showed that disrupting token query–value alignment reduced frozen-probe AUROC in both arms. The intervention contrast across training protocols was uncertain. The base-model rank-one intervention on 61 fixed traces also left the effect on cued-answer logits unresolved. These results support a statement about learned token weighting in the probe and leave the mechanism in the base model open.

[Transfer effects plot](results/dataset_transfer.pdf) · [Transfer intervals and per-dataset counts](results/transfer_intervals.csv) · [Per-seed effects](results/transfer_seed_effects.csv) · [Within-dataset AUROC curves](../results/gold_auroc_curves.pdf)

## Reproduction

Run from the repository root with the existing CueBall artifacts under `DATA_ROOT`. The attention runs read the existing sequence store. Running seeds sequentially reduces peak memory and storage traffic.

```bash
export DATA_ROOT=/workspace/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=experiments/attention_midpoint/publication/results
mkdir -p "$out"
uv run python -m experiments.attention_midpoint.publication.reliability --out "$out"
uv run python -m experiments.attention_midpoint.publication.reliability_increment --out "$out"
uv run python -m experiments.attention_midpoint.publication.judge_stability --out "$out"
uv run python -m experiments.attention_midpoint.publication.fit_transfer --out "$out" --jobs 4
for seed in 301 302 303; do
  uv run python -m experiments.attention_midpoint.train \
    --dataset-transfer --seed "$seed" --out "$out" --dry-run
  uv run python -m experiments.attention_midpoint.train \
    --dataset-transfer --seed "$seed" --out "$out"
done
uv run python -m experiments.attention_midpoint.publication.evaluate_transfer --out "$out"
uv run python -m experiments.attention_midpoint.publication.plot --out "$out"
```

[Archived experiment report](/workspace/data/ssp_vs_rsp/report/REPORT.md) · [Analysis plan](PLAN.md) · [Manuscript draft](MANUSCRIPT_RESULTS.md) · [Independent reroll intervals](results/reliability_intervals.csv) · [Metadata baseline intervals](results/reliability_increment.csv) · [Judge agreement intervals](results/judge_stability.csv)
