# What changes when a prefix disappears?

In seed 20, removing slot 7 turned an 8 back into a 3 on image 607. Keeping the slot and silencing its value widened the gap against the correct class. On another image, removing the same slot turned a correct 1 into a 6.

All four examples use the first-ranked prefix in block 0, head 0. Replacement always brings in slot 17, ranked sixth. Each cell shows the prediction and, in parentheses, the true class logit minus the strongest alternative. Positive margins favor the correct class.

| Image | Truth | Original | Zero value | Remove | Replace |
|---|---:|---:|---:|---:|---:|
| 607 | 3 | 8 (−1.035) | 8 (−1.311) | **3 (+.008)** | 8 (−.840) |
| 231 | 3 | 9 (−.108) | 9 (−.121) | **3 (+.647)** | **3 (+.012)** |
| 1723 | 1 | 8 (−.097) | **1 (+.410)** | **1 (+.293)** | 8 (−.045) |
| 363 | 1 | **1 (+.002)** | **1 (+.292)** | 6 (−.080) | 6 (−.070) |

These examples were picked after inspection. Image 607 barely crosses the decision boundary. The signed margins use labels during evaluation only. [Inspect these rows](#replay-the-analysis).

## What did the other tokens contribute?

For a single query, write the head output as the selected prefix contribution plus the rest, including the image tokens.

$$o = a_j v_j + r, \qquad o_{zero}=r, \qquad o_{drop}=\frac{r}{1-a_j}.$$

Zeroing the value leaves every attention weight in that head unchanged. Removal also scales the remaining weighted sum. Replacement keeps the four other prefixes, adds the sixth and recomputes the softmax. It holds the number of active prefixes at five but changes both the keys in use and the values. [The tests](test_mechanism.py) check the identity before projection. The residual path, MLP and downstream routing can change how that difference reaches the logits.

## Which repairs survive at the same position?

For each test image I tried all five ranks in each of four heads, resetting to the frozen model each time. A repair restores a prediction that was correct after its task and wrong at the end. Harm breaks a prediction that was right at both times. See [the original protocol](recovery.md) for the change in class competition.

| Seeds | Forgotten | Removal repairs | Also zero | Also replace | Retained | Removal harms | Also zero | Also replace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10–19 | 618 | 50 | 29 | 34 | 2,138 | 42 | 26 | 26 |
| 20–29 | 638 | 51 | 30 | 39 | 2,104 | 64 | 44 | 45 |
| 30–39 | 588 | 68 | 38 | 43 | 2,153 | 83 | 49 | 61 |

Count each seed–image pair once if at least one **same block, head and rank** gives the event in both arms. Overlap columns can share images. On seeds 20–29 replacement preserved a removal repair on 39/51 images (76.5%). On seeds 30–39 it was 43/68 (63.2%). These are label-aware opportunities across 20 positions. No rule here chooses the right position without the answer.

An image can have several successful removals. Counting each position separately gives a different picture.

| Seeds | Removal repairs | Also zero | Also replace | Removal harms | Also zero | Also replace |
|---|---:|---:|---:|---:|---:|---:|
| 10–19 | 162 | 66 | 88 | 125 | 63 | 68 |
| 20–29 | 182 | 71 | 80 | 176 | 117 | 112 |
| 30–39 | 221 | 80 | 98 | 195 | 86 | 105 |

Of the 182 repair positions in the middle cohort, 47 worked under both alternatives, 24 under zero alone, 33 under replacement alone and **78 under neither**. In those 78 cases the redistribution step from zero to removal changed the final decision to the correct class. This comparison does not establish that the removed prefix is generally harmful.

**Could the overlap simply reflect fragile images?** Keep each image and head fixed, randomly permute the five replacement ranks and leave the removal ranks alone. With d successful removals and r successful replacements in that head, the expected intersection is dr/5. Summing gives 53 expected shared repairs versus 80 observed for seeds 20–29. Shared harms also exceed this benchmark (64.4 expected, 112 observed). The other two cohorts show the same ordering. This is a descriptive benchmark. Ranks differ systematically and the trials share images and models. A position that influences the decision still offers no guarantee about the direction.

## How much depends on one seed?

![Per-seed removal outcomes and matched overlaps for both repairs and harms](paired.png)

Seed 24 supplied 18 of 55 recoverable cases in the [earlier 30-action study](recovery.md). Omitting it takes that ceiling from 55/638 (8.62%) to 37/577 (6.41%). It accounts for 3.81 of the 6.53 extra expected images recoverable with four random removals versus four boundary swaps. That advantage falls to 2.71 without it. All reported main results keep seed 24.

| Seeds | Earlier ceiling | Matched replacement per image | Matched replacement per position |
|---|---:|---:|---:|
| 10–19 | 7.48–9.57% | 65.00–70.45% | 48.87–57.66% |
| 20–29 | 6.41–9.42% | 74.47–79.41% | 42.11–46.15% |
| 30–39 | Outside original study | 58.62–66.15% | 40.00–48.19% |

Each range omits one seed at a time within its cohort and recomputes the pooled ratio. These are sensitivity ranges, not confidence intervals. The runs reuse digits and one small transformer architecture. The new seeds offer another training check on this dataset. Transfer to SMoPE remains open.

## Replay the analysis

[Per-seed counts](paired.csv) · [Leave-one-out rows](leave_one_out.csv) · [Scoring](paired.py) · [Collection](mechanism.py)

The three archives [10–19](paired_10.npz), [20–29](paired_20.npz) and [30–39](paired_30.npz) contain 174,000 matched positions in total. Each stores integer keys, the original weight of the chosen prefix at all 16 queries and four sets of ten logits. Each seed has 290 held-out test images. The calibration third never enters these tables. The saved predictions agree with every original removal and rank-five replacement on native seeds 10–29. The previously reported AVX2 examples and counts could not be reproduced exactly here. All numbers above use this run on native AVX512 with the [same library versions](native_runtime.json), extending through seed 39.

From the repository root after installing requirements, replay without PyTorch in a fresh working directory by copying the three archives and native_summary.csv there and running paired.py by path. Or run the following in a clean checkout to regenerate the summaries and inspect the examples.

```bash
python paired.py
python -m unittest test_mechanism
python - <<'PY'
from paired import read
x = read('paired_20.npz')
print(x.query('seed==20 and block==0 and head==0 and rank==1 and image in [607,231,1723,363]').T)
PY
```

For a separate retraining run with the [CPU dependencies](README.md#reproduce-on-cpu), use a new directory. The pack step writes into the current working directory. For retraining, leave the original archives in place.

```bash
python mechanism.py runs/new/traces
cp native_summary.csv runs/new/
(cd runs/new && python ../../paired.py --pack traces)
```

The earlier ceiling columns always refer to the archived native study. Omitted seed −1 means the full cohort. The chance columns permute all 20 positions within the image, while within_head columns permute five ranks within a head.

A useful next check would hold the later block's selected prefixes fixed when intervening in the first block. How many repairs survive when downstream routing cannot change?
