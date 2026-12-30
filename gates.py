"""Exact batch budgets and calibration-only cutoffs for frozen one-head swaps."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import matplotlib.pyplot as plt

BUDGETS = [.01, .05, .10, .20, .50, 1.]
FEATURES = ['head', 'gap', 'span', 'distance', 'margin']


def original(d):
    keys = ['seed','task','layer','head']
    g = d[d.method == 'near'][keys+['calls','n']].merge(
        d[d.method == 'sixth'][keys+['repaired']], on=keys, validate='1:1')
    g['expected'] = g.calls*g.repaired/g.n
    g['p_zero'] = hypergeom.pmf(0, g.n, g.repaired, g.calls)
    return g


def scores(cal, x):
    """Lower scores receive priority. No post-swap features or outcomes."""
    def scale(c, d):
        group = c.groupby('head').gap
        z = (d.gap-d['head'].map(group.mean())) / d['head'].map(group.std()).clip(lower=1e-10)
        pct = np.empty(len(d))
        for h, loc in d.groupby('head').indices.items():
            ref = np.sort(c.loc[c['head']==h,'gap'])
            pct[loc] = np.searchsorted(ref, d.gap.iloc[loc], side='right') / len(ref)
        return pd.DataFrame(dict(raw=d.gap, relative=d.gap/d.span.clip(lower=1e-10),
                                 standardized=z, percentile=pct, disagreement=-d.distance,
                                 low_margin=d.margin))
    return scale(cal, cal), scale(cal, x)


def choose(score, k, tie):
    order = np.lexsort((tie, score))
    return np.argsort(order) < k


def evaluate(d, flag):
    known = d.before == d.label
    right = d.current == d.label
    after = d.swap == d.label
    possible = known & ~right & after
    damage = known & right & ~after
    flag = np.asarray(flag, dtype=float)
    k = flag.sum()
    repairs, harms = flag @ possible, flag @ damage
    def ratio(a, b):
        return a/b if b else np.nan
    return dict(n=len(d), calls=k, intervention=k/len(d), repairs=repairs, harm=harms,
                opportunities=possible.sum(), coverage=ratio(repairs,possible.sum()),
                recovery=ratio(repairs,(known & ~right).sum()), harm_rate=ratio(harms,(known & right).sum()),
                repairs_100=ratio(100*repairs,k), harm_100=ratio(100*harms,k),
                delta_pp=100*(flag @ (after.astype(int)-right.astype(int)))/len(d),
                flips=flag @ (d.current!=d.swap), mean_shift=ratio(flag @ d['shift'], k),
                reroute_rate=ratio(flag @ d.downstream.fillna(0), flag @ d.downstream.notna()))


def experiment(d):
    c, x = [d[d.role == r].reset_index(drop=True) for r in ('cal','test')]
    assert set(c.image).isdisjoint(x.image)
    sc, sx = scores(c[FEATURES], x[FEATURES])
    tie = np.random.default_rng(int(d.seed.iloc[0])+765).random(len(x))
    groups = x.groupby('head').indices
    def record(mode, name, budget, f):
        return dict(mode=mode, rule=name, budget=budget, **evaluate(x, f))
    for budget in BUDGETS:
        k = round(budget*len(x))
        yield record('global','random',budget,np.full(len(x),k/len(x)))
        per_head_rate = round(budget*len(groups[0]))/len(groups[0])
        yield record('per_head','random',budget,np.full(len(x),per_head_rate))
        # A label-aware ceiling on repairs. Break ties by net benefit.
        benefit = (x.swap==x.label).astype(int)-(x.current==x.label).astype(int)
        oracle = benefit + ((benefit>0) & (x.before==x.label)).astype(int)
        yield record('global','oracle',budget,choose(-oracle,k,tie))
        for name in sx:
            a = sx[name].to_numpy()
            yield record('global', name, budget, choose(a,k,tie))
            threshold = sc[name].quantile(budget) if budget < 1 else np.inf
            yield record('threshold', name, budget, a<=threshold)
            equal = np.zeros(len(x),bool)
            for loc in groups.values():
                equal[loc] = choose(a[loc],round(budget*len(loc)),tie[loc])
            yield record('per_head',name,budget,equal)
    fixed = x.gap <= .01
    yield record('fixed','raw',.01,fixed)
    yield record('fixed','random_head',.01,fixed.groupby(x['head']).transform('mean'))
    yield record('fixed','random_global',.01,np.full(len(x),fixed.mean()))


def report(path='head_traces.csv.gz', reference='pilot.csv'):
    traces = pd.read_csv(path)
    g = original(pd.read_csv(reference))
    print('Original expected repairs and P(0)',g.expected.sum(),g.p_zero.prod())
    table = pd.DataFrame(dict(seed=i,**r) for i,d in traces.groupby('seed') for r in experiment(d))
    table.to_csv('gates.csv',index=False)
    counts = g.groupby(['layer','head'])[['calls','repaired']].sum()
    fig, axs = plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
    for ax,col,title,color in zip(axs,counts,['Swaps at a gap ≤ 0.01','Repairs if every case is swapped'],
                                   ['#156e71','#b54c27']):
        vals = counts[col]
        bars = ax.barh([f'Block {l}  /  head {h}' for l,h in vals.index], vals,color=color)
        ax.bar_label(bars,padding=5)
        ax.set_xlim(0,vals.max()*1.18)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.set_title(title,loc='left')
    fig.savefig('allocation.png',dpi=160)
    return table


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    report(root/'head_traces.csv.gz',root/'pilot.csv')
