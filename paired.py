"""Replay the paired traces with NumPy only for scoring, without model weights."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INDEX = ['seed','task','image','label','before','block','head','rank','slot','sixth']
ARMS = ['current','zero','drop','replacement']


def read(path):
    with np.load(path, allow_pickle=False) as t:
        assert list(t['fields']) == INDEX and list(t['arms']) == ARMS
        d = pd.DataFrame(t['keys'], columns=INDEX)
        z, w = t['logits'], t['weights']
    assert z.shape == (len(d), 4, 10) and np.isfinite(z).all()
    assert w.shape == (len(d), 16) and ((w >= 0) & (w <= 1)).all()
    assert not d.duplicated(['seed','image','block','head','rank']).any()
    assert (d.groupby(['seed','image']).size() == 20).all()
    assert (d.slot != d.sixth).all()
    d['mass'] = w.mean(axis=1)
    for k, name in enumerate(ARMS):
        scores = z[:, k].copy()
        d[name] = scores.argmax(axis=1)
        ix = np.arange(len(d)), d.label.to_numpy()
        correct = scores[ix].copy()
        scores[ix] = -np.inf
        d[name+'_margin'] = correct - scores.max(axis=1)
    return d


def counts(g, event):
    known = g.before == g.label
    repair = event == 'repair'
    eligible = known & ((g.current != g.label) == repair)
    flags = pd.DataFrame({k: eligible & ((g[k] == g.label) == repair) for k in ARMS[1:]})
    out = {'eligible': g.loc[eligible,'image'].nunique()}
    for other in ['zero','replacement']:
        flags['both_'+other] = flags['drop'] & flags[other]
        # Conditional on each image's hit counts, permute the 20 positions.
        hits = flags.groupby(g.image).sum()
        out['chance_'+other] = (hits['drop'] * hits[other]).sum()/20
        within = flags.groupby([g.image, g.block, g['head']]).sum()
        out['within_head_'+other] = (within['drop'] * within[other]).sum()/5
    flags['all_three'] = flags['both_zero'] & flags['replacement']
    for name in flags:
        out[name+'_trials'] = flags[name].sum()
        out[name+'_images'] = g.loc[flags[name],'image'].nunique()
    for name in ARMS[1:]:
        delta = g[name+'_margin'] - g.current_margin
        out[name+'_mean_abs_change'] = delta[eligible].abs().mean()
    return out


def score(d):
    return pd.DataFrame(dict(seed=seed, event=e, **counts(g,e))
                        for seed,g in d.groupby('seed') for e in ['repair','harm'])


def sensitivity(summary, prior):
    rows = []
    for (event, group), g in summary.groupby(['event', summary.seed//10]):
        for omitted in [-1, *g.seed]:
            keep = g[g.seed != omitted]
            x = keep.sum(numeric_only=True)
            row = dict(event=event, start=group*10, omitted=omitted,
                       eligible=x.eligible, drop=x.drop_images)
            for unit in ('images','trials'):
                for name in ('replacement','zero'):
                    denom = x['drop_'+unit]
                    row[name+'_'+unit] = x['both_'+name+'_'+unit]/denom if denom else np.nan
            if event == 'repair' and group < 3:
                ref = prior[prior.seed.isin(keep.seed)].sum()
                row['old_ceiling'] = ref.union/ref.lost
                row['four_drop_minus_boundary'] = ref.drop_four-ref.boundary
            rows.append(row)
    return pd.DataFrame(rows)


def plot(s):
    fig, axes = plt.subplots(2,1,figsize=(10,5.7),sharex=True,layout='constrained')
    for ax,event,title in zip(axes,['repair','harm'],['Forgotten predictions repaired','Retained predictions spoiled']):
        g = s[s.event==event]
        ax.bar(g.seed,g.drop_images,label='Removal',color='#d0dce5')
        ax.scatter(g.seed-.13,g.both_zero_images,color='#00665a',label='Also zero value',s=21)
        ax.scatter(g.seed+.13,g.both_replacement_images,color='#b43b10',marker='D',
                   label='Also replace',s=18)
        ax.set_title(title,loc='left')
        ax.set_ylabel('Seed–image pairs')
        ax.spines[['top','right']].set_visible(False)
        for p in [19.5,29.5]:
            ax.axvline(p,ls=':',lw=.8,color='gray')
        ax.set_ylim(bottom=0,top=max(g.drop_images)*1.22)
    axes[0].legend(frameon=False,ncol=3,loc='upper right',fontsize=9)
    axes[1].set(xticks=g.seed,xlabel='Training seed')
    fig.savefig('paired.png',dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', type=Path, help='Directory of individual seed files')
    args = parser.parse_args()
    groups = []
    for start in (10,20,30):
        path = f'paired_{start}.npz'
        if args.pack:
            parts = [np.load(args.pack/f'{i}.npz') for i in range(start,start+10)]
            np.savez_compressed(path, fields=INDEX, arms=ARMS,
                                **{k:np.concatenate([p[k] for p in parts])
                                   for k in ('keys','logits','weights')})
            for p in parts:
                p.close()
        groups.append(score(read(path)))
    s = pd.concat(groups, ignore_index=True)
    s.to_csv('paired.csv',index=False)
    sensitivity(s,pd.read_csv('native_summary.csv')).to_csv('leave_one_out.csv',index=False)
    plot(s)
