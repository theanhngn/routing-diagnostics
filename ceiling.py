"""Per-image counterfactual ceilings. Run in a fresh output directory."""
from pathlib import Path
import argparse
import platform
import json

import pandas as pd
import torch

from collect import observe
from pilot import K, run


def alternatives(routes):
    # Each force is a separate forward pass from the same frozen model.
    for layer, (rank, _) in enumerate(routes):
        pair = {}
        for h in range(2):
            r = rank[:, h]
            pair[h] = r[:, [0, 1, 2, 3, 5]]
            yield 'boundary', {layer: {h: pair[h]}}
            yield 'double', {layer: {h: r[:, [0, 1, 2, 5, 6]]}}
            for j in range(K):
                # The model scatters ids into a Boolean mask. Repeating
                # a surviving id leaves exactly four distinct prefixes.
                drop = r[:, :K].clone()
                drop[:, j] = r[:, (j + 1) % K]
                yield 'drop', {layer: {h: drop}}
        yield 'pair', {layer: pair}


@torch.no_grad()
def capture(net, x, y, task, before, seed, ids):
    traces = pd.concat(observe(net, x, y, task, before, seed, ids))
    rows = traces[traces['head'] == 0].copy()
    z, routes = net(x)
    current = net.readout(z).argmax(1)
    assert (rows.current.to_numpy() == current.numpy()).all()
    result = rows[['seed', 'task', 'image', 'role', 'label', 'before', 'current']].copy()
    for action, force in alternatives(routes):
        post = net.readout(net(x, force)[0]).argmax(1)
        layer = next(iter(force))
        h = next(iter(force[layer]))
        if action == 'boundary':
            expected = traces[traces['head'] == 2 * layer + h].swap
            assert (expected.to_numpy() == post.numpy()).all()
        key = f'{action}_{sum(c.startswith(action + "_") for c in result)}'
        result[key] = post.numpy()
    return traces, result[result.role == 'test']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=10)
    parser.add_argument('--stop', type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from importlib.metadata import version
    meta = dict(python=platform.python_version(), cpu=torch.backends.cpu.get_cpu_capability(),
                versions={k: version(k) for k in ['torch','numpy','pandas','scikit-learn','scipy']},
                threads=torch.get_num_threads(), start=args.start, stop_exclusive=args.stop)
    (args.output / 'runtime.json').write_text(json.dumps(meta, indent=2))
    trials, images = [], []

    def save(*batch):
        trace, records = capture(*batch)
        trials.append(trace)
        images.append(records)

    for seed in range(args.start, args.stop):
        list(run(seed, capture=save))
        print('Completed seed', seed, flush=True)
    for frames, name in [(trials, 'retrained'), (images, 'actions')]:
        pd.concat(frames).to_csv(args.output / f'{name}.csv.gz', index=False,
                                 compression={'method': 'gzip', 'mtime': 0})


if __name__ == '__main__':
    main()
