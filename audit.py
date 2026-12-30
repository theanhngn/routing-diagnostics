"""Run after study.py. All comparisons reuse the same trained snapshots."""
import numpy as np
import pandas as pd
from study import train, SEEDS, metrics
from interventions import compare


def summarize(d, prediction, reads):
    y = d.label.to_numpy()
    right = d.current.to_numpy() == y
    known = d.before.to_numpy() == y
    replay = d.historical.to_numpy() == y
    valid = prediction[:, 0] >= 0
    repair = valid & known & ~right
    retained = valid & known & right
    correct = (prediction == y[:, None]).mean(1)
    def avg(x, mask):
        return x[mask].mean() if mask.any() else np.nan
    gain = correct[valid & ~right].sum()
    loss = (1-correct[valid & right]).sum()
    delta = avg(correct, valid) - avg(right, valid)
    if valid.any():
        np.testing.assert_allclose(delta, (gain-loss)/valid.sum(), atol=1e-12)
    return dict(n=valid.sum(), reads=reads.mean(), accuracy=avg(correct, valid),
                recovery=avg(correct, repair), harm=avg(1-correct, retained),
                paired_delta=avg(correct-replay, valid), gain=gain, loss=loss,
                both=correct[repair & replay].sum(), replay_only=(1-correct[repair & replay]).sum(),
                control_only=correct[repair & ~replay].sum(), forgotten=repair.sum())


def audit(seed):
    rng = np.random.default_rng(8200 + seed)
    blocks = {}
    contributions = []
    def collect(d, s, v, now, old):
        for method, pred, reads in compare(s, v, now, old, rng):
            blocks.setdefault(method, []).append((pred, reads))
        for i in np.flatnonzero((seed == 0) & d.image.isin([856, 1030])):
            for j in np.union1d(now[i], old[i]):
                weight = np.exp(s[i, j])
                vote = weight * v[j] / max(1, v[j].sum())
                contributions.append(dict(image=d.image.iloc[i], slot=j,
                    current=j in now[i], historical=j in old[i], weight=weight,
                    **{f'class_{a}': b for a, b in enumerate(vote)}))
    d = pd.concat(train(seed, capture=collect), ignore_index=True)
    records = []
    for method, parts in blocks.items():
        pred, reads = [np.concatenate(a) for a in zip(*parts)]
        if method == 'historical':
            np.testing.assert_array_equal(pred[:, 0], d.historical)
        records.append(dict(seed=seed, method=method, **summarize(d, pred, reads)))
    return records, contributions


def sensitivity():
    for seed in SEEDS:
        for setting, args in [
            ('original', {}), ('initialization', dict(seed=0, init=seed)),
            ('example_order', dict(seed=0, order=seed)),
            ('split_with_fixed_shuffle_seeds', dict(init=0, order=0)),
            ('reverse_first_four', dict(tasks=[3, 2, 1, 0, 4]))]:
            d = pd.concat(train(**({'seed': seed} | args)))
            for group, subset in [('all', d), *d.groupby(d.label // 2)]:
                yield dict(run=seed, setting=setting, pair=group, **list(metrics(subset))[1])


if __name__ == '__main__':
    results, cases = zip(*(audit(i) for i in SEEDS))
    table = pd.DataFrame(sum(results, []))
    table[table.method == 'exclusive'].to_csv('exclusive.csv', index=False)
    table[table.method != 'exclusive'].to_csv('controls.csv', index=False)
    pd.DataFrame(sum(cases, [])).to_csv('votes.csv', index=False)
    pd.DataFrame(sensitivity()).to_csv('sensitivity.csv', index=False)
