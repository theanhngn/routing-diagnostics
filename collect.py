"""Freeze one head intervention per row. No threshold fitting in this step."""
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from pilot import run, K

SEEDS = range(10, 20)


@torch.no_grad()
def observe(net, x, y, task, before, seed, ids):
    cal, test = train_test_split(np.arange(len(ids)), test_size=2/3,
                                 random_state=101*seed+task, stratify=y.numpy())
    role = np.full(len(ids), 'test')
    role[cal] = 'cal'
    z, routes = net(x)
    logits = net.readout(z)
    top = logits.topk(2).values
    for layer, (rank, score) in enumerate(routes):
        for h in range(2):
            support = rank[:, h, :K].clone()
            a, b = rank[:, h, K-1], rank[:, h, K]
            support[:, K-1] = b
            alt, rerouted = net(x, {layer: {h: support}})
            post = net.readout(alt)
            v = net.blocks[layer].values[h]
            downstream = np.full(len(x), np.nan)
            if layer == 0:
                def selected(r):
                    return r[1][0][:, :, :K].sort(2).values
                downstream = (selected(routes) != selected(rerouted)).flatten(1).any(1).numpy()
            yield pd.DataFrame(dict(
                seed=seed, task=task, image=ids, role=role, head=2*layer+h,
                fifth=a, sixth=b, gap=score[:, h, K-1]-score[:, h, K],
                span=score[:, h, 0]-score[:, h, -1],
                distance=(v[a]-v[b]).norm(dim=1), margin=top[:, 0]-top[:, 1],
                shift=(post-logits).norm(dim=1), downstream=downstream,
                label=y, before=before, current=logits.argmax(1), swap=post.argmax(1)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frames = []

    def capture(*args):
        frames.extend(observe(*args))

    for seed in SEEDS:
        list(run(seed, capture=capture))
    pd.concat(frames).to_csv('head_traces.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    info = dict(os=platform.system(), release=platform.release(), arch=platform.machine(),
                cpu=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
                python=platform.python_version(), torch_build=torch.__config__.show(),
                versions={k: version(k) for k in ['torch','numpy','pandas','scikit-learn','scipy','matplotlib']},
                seeds=list(SEEDS), calibration='one third of held-out images per task, stratified')
    Path('environment.json').write_text(json.dumps(info, indent=2))
