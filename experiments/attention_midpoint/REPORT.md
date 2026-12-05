# Does resampling improve attention probes after the CoT midpoint?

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
| Survivors minus dropped, matched on size, label, cue and dataset | +0.006 [−0.031, +0.043] | +0.013 [−0.015, +0.042] |

The November full-size effect was larger late than early by +0.028 [+0.008, +0.048] under question resampling. The earlier capped run gave −0.010 [−0.030, +0.009]. Removing post-hoc cues moved the November timing contrast to −0.004 [−0.026, +0.020]. For the matched survivor comparison without post-hoc cues, the gold midpoint estimate was −0.020 [−0.048, +0.009]. Gemma was outside the November report’s three-model comparison and had 415 of 3,780 gold rerolls truncate. Its November full-size midpoint estimate was +0.004 [−0.009, +0.017] and its late-window estimate was +0.010 [+0.000, +0.023] from one trained pair.

The inputs were the [November SSP report](/workspace/data/ssp_vs_rsp/report/REPORT.md), [earlier SSP report](/workspace/data/ssp_vs_rsp/_backup_original_run/report/REPORT.md), [survivors-versus-dropped study](/workspace/data/ssp_vs_rsp/survivors_vs_dropped/README.txt), and their row-level held-out prediction files.

## Study design

See [methods](METHODS.md) for the cohorts, training protocol, endpoints and confidence intervals. All effects are AUROC differences in the direction of RSP or survivors. Gold is the primary holdout. SSP-all, survivor, dropped and unconfirmed holdouts are sensitivity analyses. Dataset and cue-style tables use gold strata with at least ten questions represented in each judge class. The report treats +0.01 AUROC as a practical reference chosen for this analysis.
