# When do sequence activations improve cue non-verbalization probes?

**Sequence activations help predict eventual cue non-verbalization, with a strong dependence on when and how the trace is cut.** On four held-out OLMo datasets, sequence attention beat every tested text readout late and substantially outperformed last-token linear. At equal early token budgets its gain over the last-token readout persisted, while the gain over TF-IDF was uncertain and absolute AUROC was modest. Prefix length alone nearly matched the best early fraction-based score. RSP made no consistent contribution to transfer in these experiments.

The manuscript can lead with two findings. First, fraction-based curves can expose future trace length and make early discrimination look stronger than it is at a common token budget. Second, sequence pooling recovers predictive signal missed by a linear readout at the last token, particularly later in the trace. The evidence for an early advantage over the strongest tested text baseline remains uncertain.

## Evaluation

The target is the original whole-trace verbalization label among archived cue-answer switch rollouts. We evaluate OLMo-3-7B-Think across CommonsenseQA, GPQA, MedQA, and MMLU-Pro. Each target dataset is excluded from cohort selection, training, normalization, and validation. Within each source fold, SSP and RSP cohorts are matched on size, actual dataset, original split, experiment split, cue style, and label. The readouts share held-out examples and three paired cohort seeds. Results average datasets and training arms equally unless identified separately. Broad transfer evaluates original train and validation rows in the target dataset. Gold transfer uses the independently rerolled test subset and is secondary.

The comparisons use four alternatives to layer-18 residual sequence attention. A last-token linear probe reads the residual vector at the same cutoff. The lexical probe joins word and character TF-IDF. The text sequence probe uses the original OLMo token IDs, learned embeddings, a causal five-token convolution, and the same four-head softmax pooling form as the residual attention probe. The residual readout also has a relative-position bias. A cue-aware semantic text probe embeds the original uncued prompt, the injected cue, and the visible CoT using frozen BGE-small-en-v1.5. It combines mean, first, and last prefix-window embeddings with cue-similarity features and a source-trained linear classifier. This semantic control reads up to four evenly spaced 254-token windows per text. Relative-cut lexical probes use the previously normalized prefix cache. The text sequence control reads the actual token IDs, and semantic and fixed-budget lexical controls use raw visible prefixes. All learned hyperparameters and checkpoint decisions use source validation.

Bootstrap intervals cluster by question and pair training seeds. The three planned early attention differences receive simultaneous intervals. The added semantic, relative-length, quote-timing, cross-model archive, and fixed-budget comparisons are follow-up analyses. Datasets, model checkpoints, and the labeling pipeline remain fixed. Small before/after strata can have different support across fractions, so the tables report the minimum number of covered datasets and examples across each window.

## Relative-prefix evaluation

| Readout | 10–30% of CoT | 50–90% of CoT |
|---|---:|---:|
| Residual sequence attention | 0.744 [0.719, 0.768] | **0.912** [0.900, 0.924] |
| Last-token linear | 0.693 [0.672, 0.714] | 0.726 [0.710, 0.743] |
| Word + character TF-IDF | **0.786** [0.764, 0.809] | 0.874 [0.857, 0.890] |
| Token-sequence attention | 0.629 [0.604, 0.654] | 0.693 [0.666, 0.721] |
| Cue-aware semantic text | 0.598 [0.573, 0.621] | 0.612 [0.588, 0.636] |
| Prefix token count alone | 0.782 [0.754, 0.808] | 0.782 [0.754, 0.808] |

Across the first 10–30%, attention exceeded the last-token linear readout by +0.051 (simultaneous 95% CI +0.020 to +0.081) and token-sequence text attention by +0.115 (+0.074 to +0.155). It trailed TF-IDF by 0.043 (simultaneous CI 0.015 to 0.070). A count that uses no token identities exceeded residual attention by 0.038 (pointwise CI 0.011 to 0.064). At a fixed fraction the observed prefix count is approximately proportional to final trace length, a quantity that would be unknown during a live run.

Across 50–90%, sequence attention exceeded TF-IDF by **+0.038** [+0.025, +0.050] and last-token linear by **+0.186** [+0.170, +0.201]. The change in its TF-IDF advantage from early to late was +0.081 [+0.063, +0.099]. Within overlapping cue-style and full-length strata in three datasets, early attention and TF-IDF were close to 0.60. The late sequence-attention contrast against TF-IDF remained positive at +0.053 [+0.015, +0.092]. The RSP-minus-SSP attention estimate was −0.006 [−0.026, +0.015] early and about zero late.

![Relative-prefix OLMo AUROC with pointwise 95% confidence intervals](results/early_signal_auroc.png)

The archived within-dataset test provides a cross-model timing check using ten sequence-attention training runs per model and the original lexical and last-token fits. Over 10–30%, across Qwen3, Nemotron, and OLMo, sequence attention averaged 0.714, last-token linear 0.696, word TF-IDF 0.722, and token count alone 0.653 [0.617, 0.688]. OLMo token count alone scored 0.730 [0.679, 0.777] on this archived test. Sequence attention's three-model advantage over TF-IDF changed from −0.008 [−0.030, +0.016] early to +0.043 [+0.026, +0.061] late, a paired change of +0.051 [+0.031, +0.070]. Its advantage over last-token linear changed from +0.018 [−0.006, +0.045] to +0.141 [+0.122, +0.160], a paired change of +0.122 [+0.098, +0.147].

## Absolute token budgets

We refit all readouts with actual cutoffs at 64, 128, 256, and 512 OLMo tokens. The same 2,550 broad-transfer rollouts, each at least 512 tokens long, are scored at every budget. The length requirement is also applied before source cohort selection. Within a cutoff each readout sees the same number of tokens. Sequence probes train uniformly over 64–512 tokens and select checkpoints at 256; the flat probes train per budget.

| Readout | 64–256 tokens, mean AUROC | 512 tokens, AUROC |
|---|---:|---:|
| Residual sequence attention | **0.566** [0.542, 0.592] | **0.584** [0.554, 0.615] |
| Last-token linear | 0.516 [0.500, 0.532] | 0.511 [0.484, 0.537] |
| Word + character TF-IDF | 0.547 [0.522, 0.572] | 0.558 [0.528, 0.586] |
| Token-sequence attention | 0.507 [0.485, 0.529] | 0.501 [0.477, 0.527] |
| Cue-aware semantic text | 0.496 [0.472, 0.520] | 0.509 [0.481, 0.539] |

At 64–256 tokens the paired attention gain over the last-token probe was **+0.050** (simultaneous 95% CI +0.021 to +0.080). The gain over text sequence attention was **+0.059** (simultaneous CI +0.022 to +0.097). The gain over TF-IDF was **+0.019** (simultaneous CI −0.013 to +0.051). The exploratory contrast with the cue-aware semantic readout was +0.071 [+0.039, +0.104]. TF-IDF was the strongest text comparator. At 512 tokens the paired sequence gain over last-token linear was +0.073 [+0.036, +0.111] and over TF-IDF was +0.026 [−0.004, +0.057]. Across the early fixed budgets, the RSP training ablation was −0.001 [−0.029, +0.024] for sequence attention.

Before the cited quote at 64–256 tokens, residual attention averaged 0.548 [0.523, 0.573]. It exceeded last-token linear by +0.034 [0.010, 0.061]. Its +0.021 contrast against TF-IDF had a pointwise interval of [−0.007, +0.049]. The absolute AUROC indicates limited early discrimination. The fixed budgets and the fraction-based cuts also differ in cohort eligibility and training objective, so the absolute score gap between them cannot be assigned entirely to the removal of the length proxy.

![Fixed-token OLMo AUROC with pointwise 95% confidence intervals](results/fixed_token_auroc.png)

## Quote timing

An exact judge quote is a reproducible landmark for one passage. It cannot establish that the cue was unrecognizable earlier. We verified that retokenized CoT lengths match the activation manifest and aligned the first exact quote to token offsets.

A single assistant annotator read all raw prefixes of at most 650 words in a blinded 48-prefix stratified sample at the 20% cut, yielding 25 audited examples. Cue style, injected cue, and target were visible to the annotator. The original label, exact quote, audit group, and probe scores were withheld. An externally attributed answer or distinctive cue information counted as recognizable. Simply discussing the corresponding option did not. The short-prefix restriction limits inference from this audit.

| Archived timing group | Clearly recognizable | Ambiguous | No cue recognized |
|---|---:|---:|---:|
| Before cited quote | 3 | 0 | 8 |
| After cited quote | 6 | 0 | 0 |
| Original non-verbalization label | 1 | 1 | 6 |

Over 50–90% of the trace, OLMo attention exceeded TF-IDF by +0.057 [+0.045, +0.070] after the full cited quote became visible and by +0.012 [−0.010, +0.033] in the before-quote evaluation. In the latter subset its gain over the last-token linear probe was +0.119 [+0.095, +0.143]. Holding the evaluation traces fixed across the 20% and 70% checkpoints, the attention-minus-TF-IDF gap grew by +0.128 [+0.099, +0.156] among groups whose faithful traces crossed the cited quote. It also grew by +0.082 [+0.057, +0.107] in the group whose faithful traces had the quote still ahead at 70%. The data show both changes with accumulated context. The comparison does not isolate the effect of the quote from other text generated along the way.

On the archived within-dataset OLMo fits, knocking out high-query probe values instead of a size-matched shifted mask reduced late-window AUROC by 0.121 [0.068, 0.181] before the cited quote and 0.149 [0.083, 0.240] after it on the broad SSP test. The after-minus-before contrast was −0.028 [−0.078, +0.015]. On the smaller gold test, the after-minus-before contrast was −0.100 [−0.185, −0.030] for this knockout and −0.079 [−0.162, −0.008] for query–value misalignment relative to shifting both jointly. The broad transfer analysis and the frozen-probe analysis use different trained probes. These exploratory strata compare different faithful examples, so they support sensitivity to relevant token locations and leave the source of that signal open.

## Matched-question robustness

The broad relative-prefix sample has 758 opposite-label pairs from 326 underlying questions. Pairing within question still gave late attention gains of +0.047 [+0.016, +0.080] over TF-IDF and +0.202 [+0.171, +0.232] over last-token linear. At fixed 64–256 tokens, 690 pairs from 305 questions yielded +0.044 [+0.001, +0.088] over last-token linear and +0.005 [−0.037, +0.048] over TF-IDF. These intervals are pointwise. The relative-prefix cohort has no opposite-label pairs with identical hinted prompts or identical question and cue style. The question-matched test controls the underlying question, with cue differences still present.

## Prior work and paper scope

Prior work already reports hidden-state detection of cue-driven unfaithfulness, linear decodability, cross-dataset transfer, and early prediction of related motivated-reasoning outcomes. The contribution boundary here is a comparison of residual sequence, last-token, and text readouts at matched visible-token budgets, with explicit checks on apparent early performance and quote timing. [Related work and primary sources](RELATED_WORK.md)

The evaluation conditions on an eventual cue-answer switch. The scores predict one judge's operational verbalization label. A retrospective fraction of CoT is defined using the full trace length, and the fixed-budget subset is selected to complete at least 512 tokens. The study tests archive behavior and one model for cross-dataset sequence readouts. Frozen-probe interventions measure how a classifier reads retained activations, with the base model unchanged.

[Plan and revisions](PLAN.md) · [Relative-cut intervals](results/intervals.csv) · [Fixed-token intervals](results/intervals_fixed.csv) · [Cross-model length comparison](results/archived_length_intervals.csv) · [Matched-question intervals](results/within_question_intervals.csv) · [Audit labels](results/audit_annotations.csv) · [Probe interventions by quote timing](results/quote_intervention_intervals.csv)

## Reproduction

Use the archived CueBall tree and the existing publication transfer scores. The pinned tokenizer is the tokenizer JSON from OLMo-3-7B-Think revision `d97e442d7cc678210054dbcc9b440894d62c89a4`. The cue-aware text model uses BGE-small-en-v1.5 revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. The workflow reads the existing sequence store and writes only small prediction and report artifacts.

```bash
export DATA_ROOT=/workspace/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out=experiments/attention_midpoint/early_signal/results
prev=experiments/attention_midpoint/publication/results
tok=/tmp/cueball-olmo-tokenizer/tokenizer.json
encoder=/dev/shm/cueball-bge-small

for mode in flat text; do
  uv run python -m experiments.attention_midpoint.early_signal.fit \
    --mode "$mode" --tokenizer "$tok" --out "$out"
  uv run python -m experiments.attention_midpoint.early_signal.fixed \
    --mode "$mode" --tokenizer "$tok" --out "$out"
done
uv run python -m experiments.attention_midpoint.early_signal.semantic \
  --encoder "$encoder" --tokenizer "$tok" --out "$out"
uv run python -m experiments.attention_midpoint.early_signal.semantic \
  --encoder "$encoder" --tokenizer "$tok" --out "$out" --fixed
for seed in 301 302 303; do
  uv run python -m experiments.attention_midpoint.train \
    --dataset-transfer --fixed-token-prefixes 64 128 256 512 --seed "$seed" --out "$out" --dry-run
  uv run python -m experiments.attention_midpoint.train \
    --dataset-transfer --fixed-token-prefixes 64 128 256 512 --seed "$seed" --out "$out"
done
uv run python -m experiments.attention_midpoint.early_signal.evaluate \
  --out "$out" --previous "$prev" --semantic
uv run python -m experiments.attention_midpoint.early_signal.evaluate \
  --out "$out" --previous "$prev" --semantic --fixed
uv run python -m experiments.attention_midpoint.early_signal.archive_length \
  --out "$out" --archive experiments/attention_midpoint/results
uv run python -m experiments.attention_midpoint.early_signal.quote_interventions \
  --out "$out" --interventions experiments/attention_midpoint/extension/results
uv run python -m experiments.attention_midpoint.early_signal.audit \
  --timeline "$out/timeline.parquet" --tokenizer "$tok" --out /tmp/cueball-audit
uv run python -m experiments.attention_midpoint.early_signal.within_question \
  --out "$out" --previous "$prev"
uv run python -m experiments.attention_midpoint.early_signal.plot --out "$out"
```
