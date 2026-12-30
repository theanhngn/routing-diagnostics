"""Intervene on support, keeping the final scoring function fixed."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEEDS = range(10)
N, K = 25, 5


def scores(x, keys):
    return -np.sum((x[:, None] - keys)**2, axis=2)


def predict(s, values, ids):
    weights = np.exp(np.take_along_axis(s, ids, axis=1))
    votes = values / np.maximum(1, values.sum(axis=1, keepdims=True))
    return (weights[:, :, None] * votes[ids]).sum(axis=1).argmax(axis=1)


def train(seed, *, capture=None, init=None, order=None, tasks=range(5)):
    rng = np.random.default_rng(seed)
    x, y = load_digits(return_X_y=True)
    x /= 16
    tr, te = train_test_split(np.arange(len(y)), stratify=y,
                              random_state=seed, test_size=.3)
    assert not np.intersect1d(tr, te).size
    pool = tr[y[tr] // 2 == tasks[0]]
    if init is not None:
        pool = np.random.default_rng(init).permutation(np.sort(pool))
    keys = x[pool[:N]].copy()
    if order is not None:
        tr = np.random.default_rng(order).permutation(np.sort(tr))
    values = np.zeros((N, 10))
    history = []
    for step, task in enumerate(tasks):
        for i in tr[y[tr] // 2 == task]:
            j = scores(x[[i]], keys).argmax()
            keys[j] += .12 * (x[i] - keys[j])
            values[j, y[i]] += 1
        if step == 4:
            break
        ix = te[y[te] // 2 == task]
        s = scores(x[ix], keys)
        old = (-s).argsort(axis=1)[:, :K]
        history.append((ix, old, predict(s, values, old), values.copy()))
    keys.setflags(write=False)
    values.setflags(write=False)
    for ix, old, before, previous in history:
        s = scores(x[ix], keys)
        rank = (-s).argsort(axis=1)
        now = rank[:, :K]
        swap = rank[:, [0, 1, 2, 3, 5]]
        control = now.copy()
        control[:, -1] = rank[np.arange(len(ix)), rng.integers(K, N, len(ix))]
        random = rng.random(s.shape).argsort(axis=1)[:, :K]
        rows = pd.DataFrame(dict(seed=seed, image=ix, label=y[ix], before=before,
                                 overlap=(now[:, :, None] == old[:, None]).sum((1, 2)),
                                 margin=s[np.arange(len(ix)), rank[:, 4]] -
                                 s[np.arange(len(ix)), rank[:, 5]]))
        for name, ids in dict(current=now, historical=old, sixth=swap,
                              single=control, random=random).items():
            assert (np.diff(np.sort(ids), axis=1) > 0).all()
            rows[name] = predict(s, values, ids)
            rows[name + '_ids'] = [' '.join(map(str, a)) for a in ids]
        rows['old_values'] = predict(s, previous, now)
        assert (rows.current == predict(s, values, now.copy())).all()
        if capture is not None:
            capture(rows, s, values, now, old)
        yield rows


def metrics(d):
    ok = d.before == d.label
    kept = ok & (d.current == d.label)
    lost = ok & ~kept
    for name in ['current', 'historical', 'sixth', 'single', 'random', 'old_values']:
        right = d[name] == d.label
        yield dict(method=name, accuracy=right.mean(), forgotten=lost.sum(),
                   forgetting=lost.sum()/ok.sum() if ok.any() else np.nan, retained=kept.sum(),
                   repairs=right[lost].sum(), damage=(~right[kept]).sum(),
                   recovery=right[lost].mean(), harm=(~right[kept]).mean(),
                   overlap=d.overlap.mean()/K)


if __name__ == '__main__':
    traces = pd.concat(frame for seed in SEEDS for frame in train(seed))
    traces.to_csv('traces.csv', index=False)
    pd.DataFrame(dict(seed=i, **m) for i, d in traces.groupby('seed')
                 for m in metrics(d)).to_csv('results.csv', index=False)
