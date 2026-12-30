# How much forgetting can a route change reverse?

On the ten new seeds, **19 of 638** forgotten predictions could be repaired by swapping the fifth prefix for the sixth in the right head. Trying 30 interventions raised that count to **55**. For the other 583, even knowing the answer would not have helped within this menu.

I froze the final [two-block transformer](pilot.py) and tried each action separately on the same images. A prediction counts as forgotten if it was right among the classes seen just after its task and wrong among all ten at the end. That comparison includes competition from new classes. The denominator counts each seed–image pair once, even if several actions repair it. Each row below covers 2,900 test pairs. Runs reuse the digits dataset.

## What could an oracle recover?

| CPU dispatch | Seeds | Forgotten | Swap 5→6 | Replace 4,5 with 6,7 | Drop one | Swap in both heads | Any action |
|---|---|---:|---:|---:|---:|---:|---:|
| Native AVX512 | 10–19 | 618 | 12 | 21 | 50 | 14 | 52 |
| Native AVX512 | 20–29 | 638 | 19 | 25 | 51 | 10 | 55 |
| AVX2 cap | 10–19 | 614 | 11 | 24 | 51 | 12 | 57 |
| AVX2 cap | 20–29 | 638 | 18 | 26 | 47 | 10 | 51 |

There are four single-head swaps, four double replacements, twenty removals (five ranks in each of four heads) and two paired swaps (both heads in one block). The heads in a pair each swap 5→6. The [implementation](ceiling.py) recomputes attention and allows the second block to reroute. For removal, a duplicate surviving ID in a Boolean mask leaves four active prefixes. Attention renormalizes over the remaining prefixes and image tokens.

**Does removal just get more chances?** Match the four boundary trials by drawing four distinct removals uniformly per image. With m helpful removals, the chance of at least one hit is 1 − C(20−m,4)/C(20,4). Summing those probabilities on native seeds 20–29 gives 25.53 expected recoverable cases versus 19 for the four boundary swaps. On seeds 10–19 the comparison is 22.05 versus 12. This matches candidate counts only. Removal changes support size and attention mass. It cannot identify a harmful expert in isolation.

The oracle sees labels and can abstain. A single uniformly random removal on every image instead gives **9.1 expected repairs and 8.8 expected harms** on native seeds 20–29. Among 2,104 retained predictions, 75 can be spoiled by at least one of the 30 choices. That exposure is not a policy's harm rate. Failure across the menu leaves open other routes, representation changes and classifier drift.

## Can we find the right image and head?

The [original 5% rule](calibration.md) prioritizes small gaps between the two leading class logits. It spends 580 of 11,600 single-head trials per row. Here a single image may contribute multiple repairs. Flips also include wrong-to-wrong changes.

| Dispatch | Seeds | Flips caught / possible | Repair trials | Harm trials |
|---|---|---:|---:|---:|
| Native | 10–19 | 39/39 | 17 | 15 |
| Native | 20–29 | 60/82 | 21 | 23 |
| AVX2 cap | 10–19 | 39/39 | 18 | 15 |
| AVX2 cap | 20–29 | 63/83 | 22 | 24 |

The margin is identical across all four heads of an image. To isolate head choice, take the 15 lowest-margin images per seed and allow one swap per image. Ties use image ID, then head index for head selection. On the 150 images from native seeds 20–29 an oracle could repair 17. The smallest routing gap repaired 3 and harmed 5. Largest value distance repaired 4 and harmed 10. Uniform choice gives 5.25 and 5.75 in expectation. These shortlists use a different budget from the table.

The next test I would run is a matched replacement for each removal. Can the other four prefixes stay fixed while a replacement restores the support size and preserves the repair?

## Reproduce or inspect

Python 3.12.16, PyTorch 2.9.1+cpu, one thread on the same host. Only the second command below caps PyTorch CPU dispatch. It does not emulate a different machine. The native run reproduced every parsed field of the original 10–19 trace. The capped run changed predictions even with identical splits. A separate run reported on Python 3.12.14 with AVX2 found 13/643 and 19/626. Its traces were unavailable for verification. Neither local configuration matched those counts. The cause remains unresolved.

After installing the [CPU dependencies](README.md#reproduce-on-cpu), use fresh directories on a compatible Linux host.

```bash
python ceiling.py runs/native
ATEN_CPU_CAPABILITY=avx2 python ceiling.py runs/avx2
python summarize.py runs/native
python summarize.py runs/avx2
```

[Scoring](summarize.py) checks the four boundary predictions against a separate trace collection. In actions files, indices follow block, head, then removed rank, starting at zero. Pair indices denote blocks. Group summary rows by seed range and sum counts before dividing.

| Run | Per seed | All test actions | Calibration and test swaps | Runtime |
|---|---|---|---|---|
| Native | [CSV](native_summary.csv) | [gzip](native_actions.csv.gz) | [gzip](native_retrained.csv.gz) | [JSON](native_runtime.json) |
| Capped | [CSV](avx2_summary.csv) | [gzip](avx2_actions.csv.gz) | [gzip](avx2_retrained.csv.gz) | [JSON](avx2_runtime.json) |

The [tests](test_gates.py) separate snapshot counts from structural checks. Saved runs replay without retraining. A fresh training run must preserve splits, action alignment and budgets. Its repair counts can differ.
