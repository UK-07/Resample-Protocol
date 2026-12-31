# How specific is the RSP attention-probe gain?

**The strongest result is a fixed-size attention-probe advantage relative to word TF-IDF at the CoT midpoint.** A stricter OLMo comparison reproduces the direction, with a clearer late-window gain on the broad SSP holdout. Frozen-probe interventions show that both training protocols rely on learned token weighting. The change in RSP's advantage under those interventions is uncertain.

## Protocol by probe interaction

The earlier experiment evaluated the same downstream detection target with attention over residual states, word TF-IDF on visible prefixes, and linear decoding from the last residual token. This analysis directly tests whether the RSP-minus-SSP AUROC change differs by probe. It shares the same holdout rows and draws across arms and probes, preserves common questions across models, and resamples the ten paired attention seeds. The archived flat probes were deterministic fits on the same SSP and RSP cohort definitions. Their hyperparameters were selected per fraction. The new attention probes selected checkpoints at 50%.

| Gold comparison at equal size | Mean difference in RSP gain | Pointwise 95% CI | Simultaneous 95% CI |
|---|---:|---:|---:|
| Attention minus word TF-IDF, at 50% | +0.032 | [+0.009, +0.054] | [+0.0014, +0.0627] |
| Attention minus word TF-IDF, 50–90% | +0.021 | [+0.005, +0.036] | [−0.0002, +0.0422] |
| Attention minus last-token linear probe, at 50% | +0.015 | [−0.015, +0.043] | [−0.024, +0.054] |
| Attention minus last-token linear probe, 50–90% | +0.008 | [−0.008, +0.022] | [−0.013, +0.028] |

The simultaneous intervals cover both SSP controls, both endpoints and both baseline probes on gold. The midpoint comparison with word TF-IDF survives adjustment. At full SSP size the analogous late interaction against word TF-IDF is +0.009 [−0.006, +0.025] pointwise. The gold equal-size late gain of word TF-IDF on its own is −0.003 [−0.015, +0.009]. This is compatible with a modest change in either direction. A useful distinction is between the observed sensitivity of a particular lexical baseline and a general claim about black-box access.

An exploratory result on the broad SSP holdout helps explain the interaction. The equal-size late attention-minus-TF-IDF contrast is +0.017 [+0.004, +0.028] pointwise. In the earlier analysis the attention gain alone on this holdout was +0.007 [−0.003, +0.017]. Some of the cross-probe contrast reflects weaker text-based performance under RSP on this test population.

## Exact training composition and stronger text controls

For three seeds per model, I matched equal-size SSP and RSP on experiment split, actual dataset, source split, cue style, and judge label. I refit both word and character n-gram TF-IDF on these pairs. The character baseline used hashed 3–5 character grams from the normalized visible prefixes, with support and IDF learned on training rows. Both text probes chose regularization with a common validation split. For OLMo I also trained attention on exactly the same pairs and selected its checkpoint on the same validation rows.

| Late-window comparison | RSP minus equal-size SSP | Pointwise 95% CI |
|---|---:|---:|
| Word TF-IDF, three-model gold mean | −0.006 | [−0.016, +0.004] |
| Character TF-IDF, three-model gold mean | −0.007 | [−0.018, +0.003] |
| OLMo attention, gold | +0.020 | [−0.010, +0.055] |
| OLMo attention, broad SSP holdout | +0.018 | [+0.003, +0.032] |

In the strict OLMo gold comparison, the late attention-minus-character-TF-IDF interaction was +0.025 [−0.006, +0.059]. The interaction against word TF-IDF was +0.021 [−0.012, +0.062]. This points in the same direction as the larger archival interaction, with wider uncertainty given three seeds and one model. The late OLMo text-only comparison also included zero in each of four leave-one-dataset-out tests. Those tests measured transfer for the lexical controls, and the GPQA gold fold had only 24 rollouts.

## Which parts of the frozen OLMo attention probe matter?

I scored the three exact-cohort pairs with eight forward conditions at the same held-out prefixes. The edits act on the four heads of the trained probe. Here, *queries* are the probe’s per-token weighting scores, and *values* are the token contributions it pools. The high-query knockout zeros the projected values at the top 10% of query-ranked positions per head. Its size-matched control circularly shifts the same mask inside the prefix. These are causal effects on the frozen probe's output under the specified interventions, with full-model activations held fixed.

| Gold late-window intervention | SSP AUROC change | RSP AUROC change |
|---|---:|---:|
| Replace learned pooling with a mean | −0.131 [−0.210, −0.059] | −0.112 [−0.175, −0.059] |
| Shift queries relative to values | −0.129 [−0.233, −0.007] | −0.103 [−0.192, −0.015] |
| Shift queries and values together | ≈0 | ≈0 |
| Zero high-query values vs size-matched control mask | −0.144 [−0.261, −0.052] | −0.120 [−0.204, −0.059] |

The learned weighting is important in both protocols. The sharply different effects of shifting queries alone and shifting queries with their values favor content-dependent alignment over absolute position as an explanation of probe performance. Removing the learned position term changed mean AUROC by less than 0.001. High-query knockout changed the RSP-minus-SSP gap by +0.024 [−0.036, +0.091] relative to the control knockout, so there is no clear evidence that differential use of query weighting explains RSP's gain. These pointwise intervals come from three seeds. The interventions disable components of trained probes and measure sensitivity of those particular fits.

![Paired AUROC changes under OLMo attention-probe interventions](results/olmo_probe_interventions.png)

## Judge-quote timing

I aligned exact, judge-cited spans in 106 of 110 OLMo faithful gold traces and used the existing ten training seeds. A prefix is in the before group if it ends before the first token in the quote. The after group requires the entire quote to be visible. Each comparison uses the same 120 unfaithful rollouts with the indicated faithful subset. At 50% the subsets contain 59 and 47 faithful rollouts.

| 50% CoT, equal-size controls | Attention RSP gain | Word TF-IDF RSP gain |
|---|---:|---:|
| Before the cited quote | +0.054 [+0.005, +0.107] | +0.009 [−0.035, +0.056] |
| After the cited quote | +0.008 [−0.017, +0.035] | −0.020 [−0.045, +0.003] |

The paired before-minus-after difference for attention was +0.046 [−0.005, +0.102]. The attention-minus-TF-IDF interaction before the quote was +0.045 [−0.019, +0.109]. These intervals are pointwise, and the split is exploratory. The two faithful subsets can differ in difficulty, cue style, and earlier textual evidence. A judge quote marks one cited span and can miss an earlier paraphrase or acknowledgment.

![Adjusted interaction intervals and exploratory judge-quote timing curves](results/representation_and_quote_visibility.png)

## Cued-answer logits under base-model residual edits

I ran 549 teacher-forced OLMo forwards on 61 selected gold switch rollouts, with up to eight per dataset and label. Directions were learned on training rows from last-token activations at the midpoint for exactly matched SSP and RSP cohorts, then averaged over three paired cohort samples. The intervention removed one direction from layer 18 residuals across a specified CoT window. The control added an orthogonal edit of the same per-token norm over the same positions. The model then scored the cued option against the other answer letters after a standardized answer prefix. Its intact highest-scoring option matched the cued answer on all 61 rollouts.

| Window | RSP targeted-minus-random change in cued-option log odds | RSP-minus-SSP contrast |
|---|---:|---:|
| 10–50% | −0.005 [−0.022, +0.010] | +0.008 [−0.017, +0.031] |
| 50–90% | +0.007 [−0.011, +0.025] | +0.004 [−0.022, +0.031] |

All intervals use paired question resampling. The experiment found no clear link between these directions and the cued-answer margin under this sampling and intervention. This test keeps the recorded CoT fixed and measures answer selection. The probes predict cue verbalization, so changing expression during free generation calls for a separate test.


## What to pursue next

1. Replicate the matched comparison on new questions. Predeclare the midpoint and late window, use actual dataset matching across all models, share model-selection and batching rules, and carry both word and character TF-IDF and a last-token residual readout. The primary representation-specific test should be the paired interaction, sized by question-level uncertainty. Preserve the broad holdout alongside gold and account for reroll tokens in the practical comparison.
2. Turn the timing pattern into an independently annotated test. Label the first explicit mention and first recognizable paraphrase. Use paired cued and uncued prompts with the same options, and measure whether the residual readout separates conditions before either textual cue is visible. This targets the narrower hypothesis from the quote split.
3. Test a base-model mechanism against verbalization behavior. Patch selected-layer states between matched cue conditions during generation, compare against norm- and position-matched edits, and track both cue acknowledgment and answer choice. The present answer-logit experiment used fixed traces and addressed one linear direction. A free-generation test measures the behavioral outcome that the probes label.

[Planning and revisions](PLAN.md) · [Interaction data](results/probe_interaction.csv) · [Exact text controls](results/text_controls.csv) · [Frozen-probe intervals](results/intervention_intervals.csv) · [Base-model intervals](results/base_ablation_intervals.csv)

## Reproduction

Run from the repository root with the existing environment and `DATA_ROOT`. The probe interventions reuse the OLMo sequence store and the text controls reuse the prefix text cache. The base-model experiment used OLMo checkpoint revision `d97e442d7cc678210054dbcc9b440894d62c89a4` cached temporarily in RAM. For quote alignment and base replay, set `HF_HOME` to a scratch cache containing that revision.

```bash
export DATA_ROOT=/workspace/data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
results=experiments/attention_midpoint/results
out=experiments/attention_midpoint/extension/results
.venv/bin/python -m experiments.attention_midpoint.extension.interaction --predictions "$results" --out "$out"
.venv/bin/python -m experiments.attention_midpoint.train --strict-ssp --seed 201 --out "$out" --dry-run
for seed in 201 202 203; do
  .venv/bin/python -m experiments.attention_midpoint.train --strict-ssp --seed "$seed" --out "$out"
done
.venv/bin/python -m experiments.attention_midpoint.extension.text_controls --out "$out" --jobs 8
.venv/bin/python -m experiments.attention_midpoint.extension.quote_visibility --predictions "$results" --out "$out"
.venv/bin/python -m experiments.attention_midpoint.extension.base_ablation --out "$out" --dry-run
.venv/bin/python -m experiments.attention_midpoint.extension.base_ablation --out "$out"
.venv/bin/python -m experiments.attention_midpoint.extension.summarize --out "$out"
.venv/bin/python -m experiments.attention_midpoint.extension.plot --out "$out"
.venv/bin/python -m experiments.attention_midpoint.extension.plot_interventions --out "$out"
```
