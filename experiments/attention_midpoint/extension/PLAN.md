# Follow-up plan

1. Test the paired interaction between training protocol and feature family. Compare fresh attention against archived TF-IDF and last-token linear scores for the same training-cohort definitions and gold evaluation rows. Keep 50% and the 50–90% mean as the endpoints. Resample paired questions and attention training seeds. Show the full-SSP and equal-size comparisons.
2. Refit a smaller paired OLMo study with exact dataset, source split, cue style, and label matching for equal-size SSP. Use a shared validation set. Compare frozen-probe interventions on learned token weighting and position, with a randomization control. Keep sequence files read-only and write only predictions.
3. Use inexpensive black-box controls to test whether conclusions depend on the text representation or test distribution. Interpret probe interventions as evidence about readout mechanisms. Establishing how the base model uses the cue would require an intervention on its answer logits.

The holdout and endpoints were explored in earlier work. These are robustness and mechanism experiments on existing data.

## Revision after the paired interaction

The equal-size late gold contrast is positive against word TF-IDF, while the interaction with last-token activations includes zero. This prioritizes a shared-cohort refit and character n-grams over more seed-only repetitions of the original comparison. I also added a small base-model intervention on the layer used by the probes. It removes a train-only linear readout direction from either the early or late CoT and compares the effect on cued-option log odds against an orthogonal edit with the same per-token norm. This is a teacher-forced test of one direction and one layer.

The simultaneous gold intervals across both endpoints, both SSP controls, and both baseline probes sharpen that result. The equal-size attention–word-TF-IDF interaction is +0.032 at the midpoint with a positive lower bound. The +0.021 late-window interaction narrowly includes zero after adjustment. I added an exploratory quote-visibility split on OLMo to check whether the probe advantage depends on the judge-cited words already appearing in the prefix.

## Revision after quote localization

The OLMo midpoint point estimate is larger before the faithful rollout's cited quote appears. The directly paired before-versus-after contrast includes zero, as does its interaction with TF-IDF. This is a candidate for an explicitly labeled and independently annotated cue-mention timing study. I will use the frozen-readout and base-model intervention results to assess mechanism separately from this observational split.

## Revision after the base-model edit

The original cued answer was the highest-scoring option on all 61 selected forced-choice examples. Removing the RSP-derived readout direction changed late cued-option log odds by +0.007 [−0.011, +0.025] relative to the norm-matched edit. The RSP-minus-SSP contrast was +0.004 [−0.022, +0.031]. I am keeping this as a bounded negative result for one layer and readout direction. The next base-model intervention should target verbalization itself on matched cued and uncued prompts, since both classes in the present test chose the cued answer.

## Revision after the exact-cohort fits

The stricter OLMo late effect is +0.020 on gold and +0.018 on broad SSP. The gold interaction against character TF-IDF points in the original direction with wide uncertainty. The frozen-probe tests confirm strong reliance on aligned token weighting in both arms. They do not isolate a differential attention-routing mechanism for the protocol advantage. The next study should prioritize a powered matched replication and an intervention with a verbalization endpoint.
