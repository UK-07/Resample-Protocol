# Reroll count validates cue-answer repeatability in existing CueBall traces

## Results

### Independent validation of the selection criterion

The originally collected four rerolls strongly predicted cue-answer repeatability in a separate bank of twelve rerolls. The confirmation bank comprised 1,096 held-out rollouts and was sampled by original verbalization label within cue style and dataset. We defined confirmation as selecting the cued option at least nine times in the independent bank and averaged results equally over Qwen3-8B, Nemotron-Nano-9B-v2, and OLMo-3-7B-Think. Confirmation precision was 61.5% for eligible single-sample switches and 81.8% for the three-of-four filter, a paired improvement of 20.4 percentage points (95% question-cluster interval 18.0–23.0). The filter retained 67.8% of examples and 90.5% of independently confirmed examples. It removed 67.5% of examples that failed independent confirmation (62.7–72.5). The stricter four-of-four rule raised precision to 91.0% and retained 71.2% of confirmed examples. Thus, the threshold controls an explicit precision–recall tradeoff within the eligible switch pool.

### Incremental information beyond selection metadata

We fit a logistic predictor of independent confirmation on three datasets and scored the fourth, rotating through all four datasets. Adding the original reroll count to cue style, case, verbalization label, baseline vote fields, and trace length increased macro AUROC from 0.759 to 0.901, a paired increase of 0.142 (95% interval 0.111–0.176). At identical retained counts within each dataset and model, the three-of-four rule yielded 82.9% confirmation precision versus 75.4% for the metadata-only ranking, a paired difference of 7.5 points (4.5–10.6). These tests establish incremental predictive value for repeated sampling among eligible single-sample switches under the cued prompt.

### Answer repeatability and verbalization-label agreement

Greater repeatability of the cued answer did not establish greater agreement in the accompanying verbalization labels. On examples with at least two archived binary judged cue-answer rerolls, we compared original-to-reroll agreement for survivors and drops in overlapping dataset, source-split, cue-style, case, and label strata. Agreement was 72.9% for survivors and 78.5% for drops (survivor-minus-drop difference −5.6 points, 95% interval −11.9 to +2.3). This comparison conditions on judged rerolls and uses the same judge pipeline. The selection rule has direct support as a filter for cue-answer repeatability.

### Held-out dataset transfer of verbalization probes

We compared equal-size SSP and RSP training cohorts matched on dataset, split, cue style, and verbalization label. Each fold withheld an entire dataset from cohort selection, probe fitting, validation, and feature normalization. We rotated over four datasets with three paired training runs per fold. Across the broad target cohort and prefixes at 50–90% of the chain of thought, mean RSP-minus-SSP AUROC differences were −0.0014 for word and character TF-IDF (95% interval −0.0048 to +0.0019), −0.0018 for last-token residual probes (−0.0052 to +0.0016), and −0.0025 for the joint features (−0.0051 to +0.0002). The residual-minus-text and joint-minus-text protocol interactions had simultaneous 95% intervals of −0.0060 to +0.0053 and −0.0039 to +0.0017, respectively.

For OLMo, where cached sequence representations supported attention pooling, the broad-transfer RSP effect was −0.0004 (simultaneous 95% interval −0.0102 to +0.0094), and the protocol-by-attention interaction relative to TF-IDF was +0.0001 (−0.0127 to +0.0129). At the midpoint, the OLMo attention effect was −0.0043 (pointwise 95% interval −0.0145 to +0.0080). The gold-confirmed transfer comparison was less precise (−0.0170, pointwise 95% interval −0.0741 to +0.0248). These transfer results bound the scope of the earlier fixed-size attention gain observed in within-dataset gold evaluation.

In an exploratory comparison of absolute AUROC on broad OLMo transfer, sequence attention scored approximately 0.912 in both training arms and word-and-character TF-IDF scored 0.874. The paired differences were +0.0379 (pointwise 95% interval +0.0227 to +0.0520) for SSP and +0.0380 (+0.0248 to +0.0511) for RSP. Appending last-token residuals to the lexical probe reduced mean broad-transfer AUROC across the three models by 0.0154 in SSP and 0.0165 in RSP. The attention comparison measures the performance of two concrete readouts and varies both input features and readout architecture.

### Scope of the validation

Independent sampling here means fresh generation draws under the same archived prompts and decoding settings. The confirmation bank samples eligible single-sample switches by original judge label. The confidence intervals describe question-level variability within the archived evaluation and the finite collection of models. The cue-answer endpoint measures repeatability under a fixed cue. Inferring causal cue use would require a comparison against an appropriate alternative prompt or cue. The verbalization labels come from the original judge and retain its measurement limitations.

The frozen OLMo probe was sensitive to disrupting the alignment of token attention scores and values. That observation concerns how the probe reads a recorded trajectory. In the base model, a small fixed-trace intervention along one linear probe direction did not resolve an effect on the cue-answer logit margin. Localization of a causal mechanism for cue use or cue acknowledgment remains open.
