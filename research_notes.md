# What survives a fairer comparison?

[Cases and outputs](demo.ipynb) · [Paired controls](controls.csv) · [Order experiments](sensitivity.csv) · [Transformer pilot](pilot.csv)

## The surprise in the baseline

Historical replay repaired 13.45% of forgotten predictions. Random routing repaired 13.28%. The tempting result was the gap in harm, 1.32% versus 58.00%. But a random set of five out of 25 keeps one current slot in expectation. Historical replay keeps 3.47. That makes a uniformly random route a poor test of whether the old slots themselves matter.

For each held-out image, let C be the final top five, H the earlier five and S their intersection. Hold final scores and class votes fixed. First preserve the **size** of S, then its **membership**. The same 100 outside draws per image are used for the three fill rules. Sampling without replacement from outside C can pick historical slots again. The model never sees labels in the selection function.

| Five reads per image | Accuracy | Recovery | Harm |
|---|---:|---:|---:|
| Historical H |68.06%|13.45%|1.32%|
| Random subset of C of size ∣S∣, random fill |57.14%|10.30%|16.75%|
| Highest scoring ∣S∣ in C, random fill |65.55%|2.61%|0.92%|
| Exact S, random fill |68.12%|13.19%|1.16%|
| Exact S, permute outside votes at historical weights |68.02%|12.97%|1.18%|

The last row changes the mapping between weights and votes. It retains the exact weight distribution and is a synthetic readout control. Read counts describe active slots, not elapsed time or the vectorized simulation's memory traffic.

### Did they repair the same images?

For exact S with random fill minus replay, the mean paired accuracy difference is **+0.05 percentage points**, with a sample SD of 0.42 points and a range of −0.94 to +0.47 across ten seeds. Among 127 repaired seed–image pairs, the control also repaired an expected 114.47 (90.1%). Replay alone repaired 12.53 and the control alone 7.93. Fractional counts average over draws. A small average difference can hide real disagreements.

Neither draws nor repeated appearances of an image are independent datasets. Rates are averaged across seeds, while these intersection counts pool seed–image pairs. These are exploratory comparisons on previously inspected data, with no equivalence threshold or independent confirmation set.

### Take away or put back?

Keeping only S is exactly the same operation as removing C minus H. It averages 3.47 active slots and yields 13.38% recovery with 1.08% harm. Two empty intersections are excluded, including one forgotten case. Adding the missing historical slots to C without removing anything costs 6.53 reads on average. This union recovers just 0.87% with 0.22% harm. These interventions change the read budget.

![A repair and a new error, decomposed by slot](cases.png)

Image 856 loses slot 13, a strong vote for 2. Its restored slots 9 and 20 contribute little. Image 1030 loses several votes for 1, leaving shared slot 15 strongly in favor of 8. Each bar is the unnormalized weight times the difference in class vote fractions. [All ten class contributions](votes.csv) are available. The residual uncertainty is whether identifying the removable slots is feasible without a past route.

## Why report the seeds?

The original recovery range was 1.54–45.28%. On split 0, changing only initialization yielded 4.31–31.82%. Changing only example order yielded 1.18–25.00%. The split sweep holds shuffle seeds fixed but changes which examples are available. These ranges cannot be added as variance components.

The 2–3 pair supplied 79 of 127 repairs in the original ordering. Reversing the first four pairs keeps 8–9 last and the same test population. Mean recovery fell from 13.45% to 12.28%. The first pair also initializes the keys, so this contrast mixes order and starting distribution. Pair IDs in the CSV are digit divided by two, rounded down.

## Does replay help a transformer?

A separate [CPU pilot](pilot.py) trains a tiny vision transformer **from scratch** on the same digit splits for seeds 0–4. Two blocks, two heads each, 16 image patches, 25 learned prefix key–value pairs per head and five selected by mean query score. Each task trains for 12 epochs with 24 replay examples per earlier class. All weights train, including the image encoder. This setup differs from pretrained SMoPE.

At evaluation, change one head at a time. Keep final weights fixed, recompute attention and allow later heads to respond. Forcing the current IDs must reproduce the original representation. There are 2,170 seed–image pairs, 473 forgotten and 1,577 retained. The current model gets 1,631 right. Each row reuses the full evaluation set.

| Block / head (zero-based) | Replay repairs / harm | Swap fifth for sixth, repairs / harm |
|---|---:|---:|
| 0 / 0 |3 / 1|13 / 5|
| 0 / 1 |2 / 4|3 / 1|
| 1 / 0 |6 / 5|0 / 0|
| 1 / 1 |5 / 13|1 / 2|

A label-free rule swaps only when the gap is at most 0.01. It repaired zero forgotten cases in every head. A random gate with the same number of swaps per task and head also recovered zero. This is a negative result for one uncalibrated threshold. The CSV counts changed supports, not forward passes.

With the final representation fixed, restricting the final classifier to classes visible at acquisition repairs 329 mistakes and breaks none of the retained predictions. Within that same restricted output space, restoring the earlier classifier repairs 365 but breaks 44. The old classifier over all ten classes repairs 218 and breaks 93, with some output rows still untrained at the old checkpoint. These controls need task history. They show how much the candidate label set matters and cannot establish a unique cause of forgetting.

The prototype result does not predict a large one-head replay effect here. A stronger transfer test would use a pretrained backbone and separate the effect of the intervention from downstream rerouting.

## Can the random fill accidentally recover old slots?

Yes. In the first control, slots outside the current set could include old slots. The [exclusive variant](exclusive.csv) keeps the intersection and fills only from outside **both** routes. With the same 100 random priorities per case and the same ten seeds, accuracy was 68.11%, recovery 13.16% and harm 1.14%. On average it reproduced 113.56 of the original 127 repairs (89.4%). Reintroducing the specific missing slots was unnecessary for many repairs here. Choosing the intersection still needs history.

## Revisit the zero

The original gate had a 65.64% chance of zero repairs under a random selection model with its observed allocation. [Follow the head-by-head analysis and the ten-seed calibration experiment](calibration.md).
