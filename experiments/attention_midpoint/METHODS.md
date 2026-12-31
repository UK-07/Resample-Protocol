# Attention-probe follow-up design

The outcome is AUROC for the original rollout's judged unfaithful-versus-faithful label. The gold test set contains switches for which at least nine out of 12 fresh re-rolls chose the cued answer. This independently checks that the cue-driven answer reproduces. The verbalization label still comes from the original judge. The training, validation, and test partitions are the existing question-level splits.

The primary endpoint is AUROC at exactly 50% of the completed chain of thought. The late-window endpoint averages the per-prefix AUROCs at 50%, 60%, 70%, 80%, and 90%. The 60–90% average checks the portion strictly after the midpoint. The timing contrast subtracts the average effect at 10%, 20%, 30%, and 40% from the late-window effect. This distinguishes a positive late-window effect from an improvement relative to early performance. The 100% endpoint is included in the prefix curves and kept out of the late-window average because the trace ends next to the final answer. Prefix fractions use the completed trace length and describe an offline evaluation.

## Training

The archived analysis also rescores the linear and TF-IDF controls at the same prefixes. In the survivor study their five replicates vary subset selection for the size-controlled arms. Their classifiers are deterministic. The attention reanalysis covers the November SSP studies with one fitted run per configuration and the survivor-versus-dropped study with three runs per configuration. The latter varied model initialization, training order and prefix sampling, and the sampled matched rows. Both post-hoc cue policies are included for the archived comparison. Archived predictions are aligned by rollout ID and evaluated on the November universe and gold definitions so the two SSP vintages share test rows. The earlier SSP run contains predictions for two tasks. The reanalysis uses the unfaithful-versus-faithful predictions, and the report discusses the separate unfaithful-versus-ignored results.

The fresh study uses the capped post-hoc policy and six arms per model and training seed.

| Arm | Rows |
|---|---|
| Full SSP | All eligible single-sample switches in the experiment universe |
| RSP | Switches that chose the cued answer on at least three of four re-rolls |
| Equal-size SSP | SSP subsampled to RSP's counts per split and label with the original deterministic recipe |
| Dropped | SSP switches rejected by RSP |
| Matched survivors | Surviving rows subsampled within experiment split, judge label, cue style, and source split |
| Matched dropped | Dropped rows subsampled to the same counts in each stratum |

Matched samples change with the training seed and are verified to have identical stratum counts. The November matcher used the source split field, so MedQA and MMLU-Pro can share the test stratum. A separate six-seed OLMo repeat adds the dataset identifier to all matching strata and fits just the two matched arms. It draws batches from the union of those two training cohorts and uses the same normalizer as the six-arm runs. Each arm has the same normalizer estimated from the union of eligible training rows. Corresponding hyperparameter configurations share a seed-controlled initialization, batch order, and prefix draws across arms. Each configuration uses the repository's four-head attention probe, class-balanced loss, AdamW, gradient clipping, both attention aggregations, and both learning rates. As in the prior studies, training samples random prefixes between 10% and 100%. For this follow-up, early stopping and hyperparameter selection use validation AUROC at 50% of CoT. The older studies selected on average validation AUROC across all ten fractions. Every chosen checkpoint is scored at each fraction on identical test items within each comparison.

## Uncertainty

The estimator is the arithmetic mean of the paired AUROC differences over seeds and, when pooled, over the named models. The pooled estimate gives each model equal weight. For each of 4,000 bootstrap draws, all rollouts with the same dataset and question ID receive the same Poisson(1) weight. Questions that appear in multiple models share weights. Paired arms and prefixes use identical draws. For the joint interval, the analysis also draws seed indices with replacement and averages across them. It uses a common seed draw for study bundles with the same seeds. Seed-only Student intervals use the unresampled holdout and show sensitivity to treating three archived runs as a small sample. The paired question interval holds the trained probes fixed. For archives with one seed, the two bootstrap intervals coincide.

The pointwise 95% intervals answer each comparison separately. The simultaneous bands control the ten inspected fractions within the given contrast and test set using the maximum standardized bootstrap deviation. They apply per contrast and test set. The primary-family bands cover the two gold endpoints across three comparisons together: full SSP, equal-size SSP, and matched dropped examples. The unmatched dropped comparison is descriptive. The questions, seed schedule, and matched-subset draws contribute uncertainty. The model identities, split assignments, selected activation layers, judges, and operational RSP threshold are fixed. These experiments reuse the questions on which the timing pattern was noticed, so any positive pattern would still need independent validation. A gain of +0.01 AUROC is used as a practical reference in the report.

## Reproduction

Run from the repository root. OLMo uses the existing sequence store. For the other two models, copy their collection configs from the archived survivor study, set `storage.local_dir` to separate scratch roots, dry-run each collector, and replay one model at a time. The original rollout records, point activations, and predictions can remain read-only. These runs replayed Qwen at revision `b968826d9c46dd6066d109eabc6255188de91218` and Nemotron at revision `6533e8de2c68e4536bf7c411d7a3ce5734111476`. Compared to the archived manifests, the replay should have the same token lengths keyed by rollout ID.

```bash
export DATA_ROOT=/workspace/data
out=experiments/attention_midpoint/results
model=olmo3-7b-think
.venv/bin/python -m experiments.attention_midpoint.train --model "$model" --seed 101 --out "$out" --dry-run
for seed in {101..110}; do
  .venv/bin/python -m experiments.attention_midpoint.train --model "$model" --seed "$seed" --out "$out"
done
# Add --exact-dataset-match for the six OLMo matched-cohort sensitivity runs.
# For Qwen and Nemotron, pass --activation-root with the model's replay root.
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.attention_midpoint.evaluate --out "$out"
.venv/bin/python -m experiments.attention_midpoint.plot --out "$out"
```

[intervals.csv](results/intervals.csv) records point estimates, question-only intervals, question-and-seed intervals, seed-only intervals, and simultaneous prefix bands. The `mean_without_*` rows recompute the model mean after leaving out the named model. [seed_effects.csv](results/seed_effects.csv) records the paired AUCs and differences for each test, training seed and fraction. Fresh prediction files retain the rollout IDs and chosen hyperparameters.

The completed attention study contains ten six-arm training repetitions per model and six additional two-arm OLMo repetitions. Every saved prediction has finite scores at all ten fractions and a stable rollout-ID order across runs. Test question IDs are disjoint from train and validation question IDs within each model. The weighted AUROC implementation was checked against scikit-learn, including ties, and the packed probe projections were checked against the repository implementation in both aggregation modes. The repository suite passed all 1,257 tests.

Qwen and Nemotron replay each reproduced sequence token counts on every rollout and the archived last-CoT point vectors bit-for-bit on 64 sampled rollouts. Both replay stores and their downloaded weights were staged in RAM and released after use. The experiments recorded zero container memory-limit events.
