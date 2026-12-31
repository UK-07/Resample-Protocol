# Does resampling improve attention probes after the CoT midpoint?

For the follow-up on probe readouts and matched token budgets, see [the early-signal study](early_signal/REPORT.md).


See the [existing-data publication analysis](publication/REPORT.md) for independent reroll validation and leave-one-dataset-out tests.

**Pursue a focused replication of the fixed-size training gain.** Across three models and ten training seeds per model, RSP improved gold-set attention AUROC by **+0.018 across 50–90% of CoT** against equal-size SSP. The adjusted 95% interval was **[+0.002, +0.034]**. Against full SSP, the estimate was **+0.006 [−0.010, +0.022]**. The full-SSP comparison leaves the practical benefit of deploying the protocol unresolved. The equal-size gain was similar before and after the midpoint.

## Prior evidence

I reviewed the November SSP versus RSP report, the earlier archived SSP run, and the survivors-versus-dropped follow-up. The strongest result is label confirmation. In the capped variant, 81% of retained unfaithful switches and 82% of retained faithful switches chose the cued answer on at least nine of 12 fresh rerolls. For all SSP switches, the corresponding rates were 61% and 58%. RSP therefore enriches for repeatable cue-driven answers under this operational definition.

In the November report, the gold AUROC differences averaged across ten CoT fractions and three models were +0.000 for attention, −0.008 for linear, and −0.004 for TF-IDF at full size. Equalizing training counts gave +0.009, +0.008, and −0.001. In the survivor-versus-dropped study, the raw gold gains for linear (+0.031) and TF-IDF (+0.027) also shrank after matching the training composition (+0.004 and +0.0001). The earlier archive includes a separate unfaithful-versus-ignored task. Its full-size attention gain on gold averaged +0.019 across models and fractions (95% question interval −0.012 to +0.052), driven by Nemotron. On the SSP test set the mean was −0.042 (−0.064 to −0.021). This is a distinct label comparison.

On gold, the capped, three-model archived results were as follows. Intervals resample test questions for all rows and also training replicates for the three-seed survivor study.

| Archived comparison | At 50% CoT | Mean across 50–90% CoT |
|---|---|---|
| Earlier SSP, RSP minus full SSP | −0.019 [−0.043, +0.006] | −0.010 [−0.025, +0.005] |
| November SSP, RSP minus full SSP | −0.001 [−0.029, +0.027] | +0.011 [−0.006, +0.030] |
| November SSP, RSP minus equal-size SSP | +0.011 [−0.014, +0.037] | +0.015 [−0.002, +0.032] |
| Raw survivors minus dropped | +0.040 [−0.019, +0.088] | +0.038 [−0.012, +0.081] |
| Survivors minus dropped, matched on size and label only | +0.030 [−0.009, +0.070] | +0.037 [+0.004, +0.074] |
| Survivors minus dropped, matched on size, label, cue and source split | +0.006 [−0.031, +0.043] | +0.013 [−0.015, +0.042] |

The archived matched arms were balanced before the post-hoc cap. Applying that cap separately left residual differences. Across the nine archived model-by-seed runs, the sum of absolute count differences across matching strata ranged from 10 to 34 rows. The fresh fits cap before matching and verify exact balance on the matching fields.

The November full-size effect was larger late than early by +0.028 [+0.008, +0.048] under question resampling. The earlier capped run gave −0.010 [−0.030, +0.009]. Removing post-hoc cues moved the November timing contrast to −0.004 [−0.026, +0.020]. For the matched survivor comparison without post-hoc cues, the gold midpoint estimate was −0.020 [−0.048, +0.009]. Gemma was outside the November report’s three-model comparison and had 415 of 3,780 gold rerolls truncate. Its November full-size midpoint estimate was +0.004 [−0.009, +0.017] and its late-window estimate was +0.010 [+0.000, +0.023] from one trained pair.

On the same late-window gold endpoint, the November full-size linear control gave −0.011 [−0.018, −0.003] and TF-IDF gave −0.004 [−0.014, +0.007]. With equal training sizes those became +0.010 [−0.0004, +0.021] and −0.003 [−0.015, +0.009]. The late size-controlled estimate was therefore similar for attention and linear under question resampling in that single archived SSP comparison.

The inputs were the [November SSP report](/workspace/data/ssp_vs_rsp/report/REPORT.md), [earlier SSP report](/workspace/data/ssp_vs_rsp/_backup_original_run/report/REPORT.md), [survivors-versus-dropped study](/workspace/data/ssp_vs_rsp/survivors_vs_dropped/README.txt), and their row-level held-out prediction files.

## Study design

See [methods](METHODS.md) for the cohorts, training protocol, endpoints and confidence intervals. All effects are AUROC differences in the direction of RSP or survivors. Gold is the primary holdout. SSP-all, survivor, dropped and unconfirmed holdouts are sensitivity analyses. Dataset, cue-style and case tables use gold strata with at least ten questions represented in each judge class. The report treats +0.01 AUROC as a practical reference chosen for this analysis.


## Fresh attention-probe results

I ran ten repetitions of all six attention-probe arms for each of Qwen3-8B, Nemotron-Nano-9B-v2, and OLMo-3-7B-Think. The analysis averages the three models equally. There are two sources of sampling uncertainty in the 95% intervals below, paired training replicates and paired held-out questions. The three controlled comparisons are adjusted jointly across both primary endpoints. The raw survivors-versus-dropped comparison is descriptive and uses pointwise intervals.

| Gold test comparison | At 50% CoT | Mean across 50–90% CoT |
|---|---:|---:|
| RSP minus full SSP | +0.0080 [−0.0148, +0.0308] | +0.0058 [−0.0104, +0.0221] |
| RSP minus equal-size SSP | +0.0246 [+0.0005, +0.0486] | +0.0178 [+0.0019, +0.0337] |
| Survivors minus matched dropped | +0.0384 [+0.0005, +0.0762] | +0.0407 [+0.0069, +0.0745] |
| Survivors minus all dropped, pointwise | +0.0453 [+0.0164, +0.0760] | +0.0526 [+0.0283, +0.0778] |

![AUROC differences at every CoT prefix with simultaneous 95% prefix bands](results/gold_attention_by_prefix.png)

**Fixed training size.** All three model means favored RSP on gold at the midpoint and over the late window. The late gains were +0.016 for Qwen, +0.017 for Nemotron, and +0.021 for OLMo. The pooled late-window estimate was positive in all ten seed averages. The benefit strictly after the midpoint, at 60–90%, was +0.016 [+0.005, +0.028] pointwise. The late-minus-early contrast was −0.0003 [−0.017, +0.018]. The evidence supports a fixed-size benefit on gold over this range, with little indication that 50% marks its onset. The adjusted lower bound also falls below the +0.01 practical reference.

**Survivors versus matched drops.** The late-window gain was +0.063 for Qwen, +0.024 for Nemotron, and +0.035 for OLMo. The pooled effect remained +0.039 [+0.013, +0.068] on gold when post-hoc examples were removed from testing, with capped training held fixed. The timing contrast was +0.022 [−0.001, +0.046] on gold. This is suggestive of a larger late effect, with the joint interval still including zero. A question-only interval for the same timing contrast, [+0.008, +0.036], would give a stronger impression than the repeated training supports.

**Different test populations.** On the full SSP holdout, the mean 50–90% effects were +0.002 [−0.008, +0.011] against full SSP, +0.007 [−0.003, +0.017] against equal-size SSP, and +0.029 [+0.007, +0.052] against matched drops. The late comparison against matched drops was smaller and inconclusive on the unconfirmed and dropped holdouts. These are pointwise intervals. The gold test set measures performance conditional on the cue-driven answer reproducing in independent rerolls.

The absolute AUROC curves show mean performance for each training arm. Their shaded regions are pointwise 95% intervals over questions and seeds. Use the paired difference intervals above to assess the protocol effect. [AUROC curves](results/gold_auroc_curves.png) · [Curve data](results/gold_auroc_curves.csv)

## OLMo with actual dataset matching

The source-split field used in the earlier matcher groups MedQA and MMLU-Pro under `test`. I repeated the comparison with the dataset identifier included in every matching stratum. The exact match used 718 train and 122 validation rows per arm, versus 729 train and 134 validation rows per arm in the main OLMo fits.

| Holdout | At 50% CoT | Mean across 50–90% CoT |
|---|---|---|
| Gold | +0.015 [−0.025, +0.056] | +0.009 [−0.020, +0.039] |
| Full SSP test set | +0.019 [−0.006, +0.044] | +0.012 [−0.006, +0.029] |

Five of six strict repeats favored survivors at the midpoint and over 50–90% of CoT on gold. The stricter late-window estimate is smaller than the +0.035 in the main OLMo fits. This sensitivity run also uses batches drawn from the two matched arms, so the change in magnitude cannot be attributed to the dataset field alone.


## Recommendation

Use the fixed-size gold result as a reason to run one confirmatory study on new questions. Match SSP and RSP by actual dataset, cue style and label. Fix the midpoint and late window before looking at the test predictions, and compare both a fixed number of labeled training rows and a fixed generation-token budget. The current result measures performance per retained training row. The extra rerolls matter when judging whether the protocol is worth its cost.

For a paper revision, the supported downstream claim is a modest fixed-training-size gain on gold-confirmed switches. The results favor reporting the separate label-confirmation gain and showing the full-SSP comparison alongside the fixed-size result. A claim of a general monitoring gain or a special transition at 50% would require stronger evidence. Fresh fits reused the original held-out questions, and checkpoint selection used midpoint validation AUROC in the new study.

[Full interval table](results/intervals.csv) · [Paired seed effects](results/seed_effects.csv) · [Methods and reproduction](METHODS.md)

[Follow-up on the TF-IDF comparison, quote timing, and activation interventions](extension/REPORT.md)
