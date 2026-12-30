# A close routing decision can leave the prediction unchanged

In the first pilot, swapping the fifth prefix for the sixth whenever their scores differed by at most 0.01 repaired **zero** forgotten predictions. That number becomes easier to interpret once we ask where the rule spent its budget.

![The most frequently selected heads had the fewest repair opportunities](allocation.png)

## What could a random choice have repaired?

Block 1 received 1,317 of 1,720 swaps (76.6%). Swapping every image there would have repaired just one case. Block 0, head 0 accounted for 13 possible repairs and received 32 swaps.

Within each seed, task, block and head, let N be the image count, R the number repaired by unconditional swapping, and K the number selected by the fixed rule. Uniform sampling without replacement gives KR/N expected repairs. Summing over the 80 groups in [the original pilot](pilot.csv) gives **0.396**. Multiplying their hypergeometric zero probabilities under independent group draws gives **65.64%**. Zero is common with that allocation. This calculation conditions on the observed budgets and potential outcomes. It cannot tell us whether changing the allocation would help.

## A second test with separate calibration images

For seeds 10–19 the same training procedure reserves 30% of digits before training. For each earlier task, split those held-out images into a stratified calibration third and a test remainder. Each image stays in one role across all heads within a run. The 10 runs reuse the dataset and can share images. They are exploratory repetitions, not independent external validation.

Freeze the final model. For every image, measure the effect of swapping ranks five and six in exactly one head. Recompute attention and allow the second block to respond. Each test image yields four separate potential outcomes. The 11,600 trials represent 2,900 seed–image pairs. A rule may select several heads for one image, each evaluated separately. The reported budget counts single-head swaps, without claiming equivalent wall time savings.

The original 0.01 threshold selected 1,748 trials and repaired two cases while spoiling one retained prediction. Expected repairs under random selection were 1.58 matching its head allocations within seed and 2.86 matching only its total within seed.

### Spending the same 20% budget

Each row uses 2,320 swaps. Repairs are previously correct, now forgotten predictions restored by a swap. Harm counts retained predictions lost. Net accuracy uses all test trials including initially wrong ones. Variation is the sample SD across seed-level changes in percentage points.

| Priority | Repairs | Harm | Label changes | Net accuracy, pp ± SD |
|---|---:|---:|---:|---:|
| Small raw gap |2|2|4|0.000 ± .070|
| Gap divided by the image's head score range |2|2|4|0.000 ± .070|
| Within-head standardized gap |5|3|10|+.026 ± .082|
| Within-head percentile |5|4|10|+.009 ± .086|
| Large distance between prefix values |3|0|3|+.026 ± .058|
| Small gap between leading class logits |17|15|39|+.017 ± .226|
| Random, expectation |3.4|3.0|7.8|+.003 ± .045|

Give each head its own equal quota and the raw, standardized and percentile rules each repair five and harm four. Within a head, standardizing preserves rank and empirical percentiles can introduce ties. The change from two repairs to five under global ranking is consistent with reallocating swaps. The data offer little evidence of better ranking inside a head.

### Finding a flip is different from choosing a useful swap

At just 5% of the global budget (580 swaps), prioritizing the smallest final classification margins captured **all 39 label changes**. Those included all 17 repairs and all 15 harms. The 17 repair opportunities occurred in just 12 distinct seed–image pairs. Three seeds offered no repair at all. Knowing that a decision is fragile leaves the direction of the change unresolved.

A classifier margin requires the unmodified forward pass. A router gap is available earlier. The value-distance rule reads an additional vector. None of the gate features use the alternative logits. This is a diagnostic replay of potential outcomes, not a measured speedup. A future test could compare signed contributions to the leading two class scores on fresh data.

## How to read the files

- [gates.csv](gates.csv) records six budgets (1, 5, 10, 20, 50 and 100%) by seed. **global** ranks each seed's unlabeled batch. **per_head** rounds each head quota independently. **threshold** fixes cutoffs using calibration quantiles and reports realized calls. **fixed** uses 0.01 as a gap cutoff, not a budget fraction. Random rows are analytic expectations. Oracle uses labels to prioritize repairs and is only a ceiling.
- [gates.py](gates.py) fits means, standard deviations and empirical CDFs per head on calibration images. Relative gap divides by the 25-score range for that image. Ties in exact budgets use seeded random priorities. Recovery and harm rates use forgotten and retained denominators respectively. Coverage divides by possible repairs. Empty denominators are missing.
- [head_traces.csv.gz](head_traces.csv.gz) contains the before, current and alternative predictions, prefix IDs, Euclidean value distance, logit displacement and whether any later head changed its selected set. Downstream changes are undefined for the last block. These data support gate replay without retraining. They do not contain full weights.
- [Environment](environment.json) describes the new trace collection. The original five-seed CSV is preserved. The earlier cross-environment check reported 1,636 correct and 469 forgotten versus 1,631 and 473 in the original. The source of drift is unresolved. Retraining reports numeric differences separately from replay checks.

[Retraining and 30 interventions](recovery.md) · The 39/39 result above is specific to this snapshot. On ten new native seeds the same budget captured 60/82 changes.
