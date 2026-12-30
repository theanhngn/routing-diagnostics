# Can an old route recover a forgotten prediction?

On image **856** in seed 0, the final model reads a 1 as a 2. Give it the five memory slots it picked when it first learned that digit and it reads 1 again. On image **1030**, the same intervention turns a correct 1 into an 8.

This CPU experiment uses a single sparse prototype memory on [UCI digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) via scikit-learn. The question comes from [SMoPE](https://github.com/Minhchuyentoancbn/SMoPE). The baseline below uses no SMoPE checkpoints. A separate [two-block transformer pilot](research_notes.md#does-replay-help-a-transformer) tests how far the result carries.

![Slot contributions for a repair and a new error](cases.png)

## Which slots mattered?

Historical routes keep 3.47 of five current slots on average. A uniformly random route keeps just one in expectation. Keep exactly the shared slots, fill the rest at random, and the control reproduces about **90% of the repairs** made by replay. Keeping the same number of slots at random causes far more damage.

[Read the investigation](research_notes.md) · [Explore the executed notebook](demo.ipynb) · [Inspect paired results](controls.csv)

Could random fill have drawn the old slots again? Excluding every slot in either route still reproduced **89.4%** of replay repairs. [Exclusive control](research_notes.md#can-the-random-fill-accidentally-recover-old-slots)

## The cost of a repair

Hypothesis: replaying historical slots recovers more forgotten examples than a random set of five. The mean rates are remarkably close. The clearest separation comes from looking at what each intervention breaks.

| Final intervention | Accuracy | Recovery | Harm |
|---|---:|---:|---:|
| Current |65.51%|0|0|
| Historical IDs |68.06%|13.45% ± 12.54|1.32%|
| Random five |30.97%|13.28% ± 5.54|58.00%|
| Replace fifth with sixth |65.44%|1.97%|0.89%|
| Replace fifth with random outsider |65.51%|1.43%|0.59%|
| Restore old votes on current IDs |70.37%|27.76%|2.48%|

Means over seeds 0–9. ± is sample SD in percentage points. Repeated splits share images. The small differences in recovery do not establish a reliable advantage.

![Across-seed comparison](comparison.png)

- **Recovery** counts repairs among initially correct images now wrong. **Harm** counts new errors among initially correct images still right. **Accuracy** includes initially wrong images too. Across runs, 27.87% of initially correct predictions were lost.
- [Open the quick demo](demo.ipynb) in Jupyter with pandas and [traces.csv](traces.csv) alongside it. Inspect both examples, then group repairs by the number of shared slots. IDs are zero-based dataset indices.
- Each seed reserves a stratified 30% test set. Five successive tasks introduce 0–1 through 8–9. Initialize 25 keys from task one. Each training image pulls its nearest key 12% closer and adds one class vote. Evaluate each of the first four tasks immediately and again after task five.
- For every intervention except restored votes, freeze all final keys and votes. Score 25 slots by negative squared distance and combine five normalized vote vectors weighted by exponentiated scores. Historical replay stores five IDs per image and recomputes weights. Each additional route reuses distances and needs five vote reads. The control replaces rank five uniformly from ranks 6–25.
- Restoring old votes gives privileged access to the earlier class distribution. It changes the readout and suppresses future classes. There is no separate classifier here. A repair alone cannot isolate the cause of forgetting. Replaying an image's own history also offers no rule for routing a new image.

## One head at a time

In a small transformer trained from scratch, replaying one head repaired only 2–6 of 473 forgotten cases, depending on the head. Restricting output to previously visible classes repaired 329. That second intervention needs privileged history. [Protocol, classifier checks and the failed near-tie rule](research_notes.md#does-replay-help-a-transformer).

The original threshold spent 77% of its swaps in the block with only one of 17 repair opportunities. In the original ten-seed calibration run, ranking by classification margin found all 39 label changes with just 5% of the swaps. That included every repair and every newly broken retained prediction. [What did head calibration change?](calibration.md)

![Original intervention allocation and opportunities](allocation.png)

On ten new seeds the same rule caught 60 of 82 changes. Even with the right head, the swap could repair only 19 of 638 forgotten predictions. [What changed when I tried 30 interventions?](recovery.md)

Removing one prefix can repair a prediction even when silencing its value leaves the answer wrong. [Compare four images at the same slot, then inspect all 30 seeds](mechanism.md).

## Reproduce on CPU

From the repository root in a Python 3.12 virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest
python reproduce.py
```

The default replays the saved head traces without PyTorch. Use `python reproduce.py --study prototype` for the original memory, exclusive control, order study and figures. To retrain the pilot and calibration cohorts (see [recovery](recovery.md) for the extended runs):

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python reproduce.py --study all
```

Each invocation creates a fresh directory under runs. The repository root holds reference data. The runner compares prototype tables and saved-trace replay to their references. Retraining produces pilot_delta.csv and gate_delta.csv because optimization can vary across CPU environments. The allocation plot always summarizes the original pilot. For training only use `--study transformer`. The notebook reads saved files from the repository root with pandas and IPython.

[Prototype training](study.py) · [Controls](interventions.py) · [Pilot](pilot.py) · [Trace collection](collect.py) · [Evaluation](gates.py)
