"""Summarize one fresh ceiling.py run without pooling repeated images as independent data."""
import sys
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from gates import choose, evaluate

WIDTHS = {'boundary': 4, 'double': 4, 'drop': 20, 'pair': 2}


def ceilings(a):
    lost = (a.before == a.label) & (a.current != a.label)
    kept = (a.before == a.label) & (a.current == a.label)
    out = dict(images=len(a), lost=lost.sum(), kept=kept.sum())
    sets = {k: list(a.filter(regex=f'^{k}_').columns) for k in WIDTHS}
    assert {k: len(v) for k, v in sets.items()} == WIDTHS
    sets['union'] = sum(sets.values(), [])
    for name, columns in sets.items():
        good = a[columns].eq(a.label, axis=0)
        out[name] = (lost & good.any(axis=1)).sum()
        out[name + '_at_risk'] = (kept & ~good.all(axis=1)).sum()
        out[name + '_random'] = good.loc[lost].mean(axis=1).sum()
        out[name + '_random_harm'] = (~good.loc[kept]).mean(axis=1).sum()
    # Four distinct removals out of twenty, sampled uniformly per image.
    hits = a[sets['drop']].eq(a.label, axis=0).sum(axis=1)
    def hit_probability(n):
        return 1 - comb(20 - int(n), 4) / comb(20, 4)
    out['drop_four'] = hits[lost].map(hit_probability).sum()
    out['drop_four_at_risk'] = (20 - hits[kept]).map(hit_probability).sum()
    return out


def check(d):
    groups = d.groupby('image')
    assert set(d.role) == {'cal', 'test'}
    assert (groups.size() == 4).all() and (groups['head'].nunique() == 4).all()
    for key in ['role', 'label', 'before', 'current', 'margin']:
        assert (groups[key].nunique() == 1).all()


def detection(d):
    check(d)
    x = d[d.role == 'test'].reset_index(drop=True)
    tie = np.random.default_rng(int(d.seed.iloc[0]) + 765).random(len(x))
    flag = choose(x.margin, round(.05 * len(x)), tie)
    result = evaluate(x, flag)
    out = {k: int(result[k]) for k in ['calls', 'flips', 'repairs', 'harm']}
    out['possible_flips'] = (x.current != x.swap).sum()
    out['possible_repairs'] = result['opportunities']
    # A separate budget of 15 images, exactly one action per image.
    ids = x.drop_duplicates('image').sort_values(['margin', 'image']).image.iloc[:15]
    picked = x[x.image.isin(ids)]
    good = (picked.before == picked.label) & (picked.current != picked.label) & (picked.swap == picked.label)
    out['shortlist_oracle'] = picked.loc[good, 'image'].nunique()
    for rule, key, ascending in [('gap','gap',True), ('distance','distance',False), ('random','gap',True)]:
        one = picked.sort_values([key, 'head'], ascending=[ascending, True]).drop_duplicates('image')
        weight = np.full(len(picked), .25) if rule == 'random' else picked.index.isin(one.index)
        metrics = evaluate(picked, weight)
        for k in ['repairs', 'harm']:
            out[rule + '_' + k] = metrics[k]
    return out


def summary(d, a):
    for seed, group in d.groupby('seed'):
        rows = a[a.seed == seed].set_index('image', verify_integrity=True)
        test = group[group.role == 'test']
        for h in range(4):
            part = test[test['head'] == h].set_index('image').loc[rows.index]
            assert len(rows) * 4 == len(test)
            assert (rows[f'boundary_{h}'] == part.swap).all()
            for key in ['label', 'before', 'current']:
                assert (rows[key] == part[key]).all()
        yield dict(seed=seed, **ceilings(rows), **detection(group))


if __name__ == '__main__':
    base = Path(sys.argv[1])
    d = pd.read_csv(base / 'retrained.csv.gz')
    a = pd.read_csv(base / 'actions.csv.gz')
    pd.DataFrame(summary(d, a)).to_csv(base / 'summary.csv', index=False)
