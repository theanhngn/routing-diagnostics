"""Per-slot evidence and paired results for the quick demo."""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.datasets import load_digits

images = load_digits().images
votes = pd.read_csv('votes.csv')
colors = {'shared':'#08776c', 'removed':'#bb4932', 'added':'#4554ae'}
fig = plt.figure(figsize=(11, 6), layout='constrained')
gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.8])
for i, (image, rival) in enumerate([(856, 2), (1030, 8)]):
    ax = fig.add_subplot(gs[i, 0])
    ax.imshow(images[image], cmap='Greys', interpolation='nearest')
    ax.axis('off')
    ax.set_title(f'Image {image}   /   label 1', fontsize=11)
    d = votes[votes.image == image].copy()
    d['group'] = np.select([d.current & d.historical, d.current], ['shared','removed'], default='added')
    d['margin'] = d.class_1 - d[f'class_{rival}']
    d = d.sort_values('margin')
    ax = fig.add_subplot(gs[i, 1])
    ax.barh(range(len(d)), d.margin, color=d.group.map(colors))
    ax.set_yticks(range(len(d)), [f'{g}   #{s}' for g,s in zip(d.group,d.slot)])
    ax.axvline(0, color='#263e51', lw=.8)
    ax.set_title(('Repair    1 → 2 → 1' if i == 0 else 'New error    1 → 1 → 8')+
                 f'      /      vote for 1 minus vote for {rival}',loc='left', fontsize=12)
    ax.spines[['top','right','left']].set_visible(False)
fig.savefig('cases.png', dpi=160)
