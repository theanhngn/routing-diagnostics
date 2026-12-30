"""Intervene on one selected prefix at a time, keeping the training path fixed."""
import argparse
from pathlib import Path
import numpy as np
import torch
from pilot import K, run
from ceiling import capture

FIELDS = ['seed', 'task', 'image', 'label', 'before', 'block', 'head', 'rank', 'slot', 'sixth']
ARMS = ['current', 'zero', 'drop', 'replacement']


@torch.no_grad()
def measure(net, x, y, task, before, seed, ids):
    _, actions = capture(net, x, y, task, before, seed, ids)
    keep = np.isin(ids, actions.image)
    z, routes = net(x)
    base = net.readout(z)
    for layer, (rank, _) in enumerate(routes):
        for h in range(2):
            r = rank[:, h]
            for j in range(K):
                slot = r[:, j]
                cache = {}

                def record(w, v):
                    cache['weight'] = w[:, h].gather(
                        2, slot[:, None, None].expand(-1, w.size(2), 1)).squeeze(-1)

                zero = net(x, zero={layer: (h, slot)}, inspect={layer: record})[0]
                logits = [base, net.readout(zero)]
                for new_id in [r[:, (j+1) % K], r[:, K]]:
                    chosen = r[:, :K].clone()
                    chosen[:, j] = new_id
                    alt = net(x, {layer: {h: chosen}})[0]
                    logits.append(net.readout(alt))
                key = 2*layer+h
                np.testing.assert_array_equal(logits[2].argmax(1).numpy()[keep],
                                              actions[f'drop_{key*K+j}'])
                if j == K-1:
                    np.testing.assert_array_equal(logits[3].argmax(1).numpy()[keep],
                                                  actions[f'boundary_{key}'])
                data = [seed, task, ids, y.numpy(), before.numpy(), layer, h, j+1,
                        slot.numpy(), r[:, K].numpy()]
                keys = np.stack(np.broadcast_arrays(*data), axis=1).astype(np.int16)
                yield (keys[keep], torch.stack(logits, 1).numpy()[keep],
                       cache['weight'].numpy()[keep])


def save(records, path):
    keys, logits, weights = map(np.concatenate, zip(*records))
    np.savez_compressed(path, keys=keys, logits=logits, weights=weights,
                        fields=FIELDS, arms=ARMS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=10)
    parser.add_argument('--stop', type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in range(args.start, args.stop):
        records = []
        list(run(seed, capture=lambda *batch: records.extend(measure(*batch))))
        save(records, args.output / f'{seed}.npz')
        print(seed, flush=True)
