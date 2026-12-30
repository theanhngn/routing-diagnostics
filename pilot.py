"""Small from-scratch vision transformer. CPU, no network or external weights."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

WIDTH, HEADS, DIM, K = 32, 2, 16, 5


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3*WIDTH))
        self.keys = nn.Parameter(torch.randn(HEADS, 25, DIM)*.3)
        self.values = nn.Parameter(torch.randn(HEADS, 25, DIM)*.3)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 64),
                                 nn.GELU(), nn.Linear(64, WIDTH))

    def forward(self, x, force, zero=None, inspect=None):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, HEADS, DIM).permute(2, 0, 3, 1, 4)
        prefix = q @ self.keys.transpose(-1, -2) / DIM**.5
        score = prefix.mean(2)
        rank = score.argsort(descending=True)
        ids = rank[:, :, :K].clone()
        for head, chosen in force.items():
            ids[:, head] = chosen
        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(2, ids, True)
        logits = torch.cat((prefix.masked_fill(~mask[:, :, None], -torch.inf),
                            q @ k.transpose(-1, -2) / DIM**.5), -1)
        all_v = torch.cat((self.values.expand(b, -1, -1, -1), v), 2)
        weights = logits.softmax(-1)
        if zero is not None:
            # Change only one prefix value per example, after softmax.
            h, slot = zero
            all_v[torch.arange(b), h, slot] = 0
        if inspect is not None:
            inspect(weights, all_v)
        out = (weights @ all_v).transpose(1, 2).reshape(b, n, WIDTH)
        x = x + self.proj(out)
        return x + self.mlp(x), (rank, score.gather(2, rank))


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(1, WIDTH, 2, 2)
        self.position = nn.Parameter(torch.randn(1, 16, WIDTH)*.1)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.readout = nn.Linear(WIDTH, 10)

    def forward(self, images, force=None, zero=None, inspect=None):
        x = self.patch(images).flatten(2).transpose(1, 2) + self.position
        routes = []
        for layer, block in enumerate(self.blocks):
            x, route = block(x, (force or {}).get(layer, {}),
                             (zero or {}).get(layer), (inspect or {}).get(layer))
            routes.append(route)
        return x.mean(1), routes


@torch.no_grad()
def probe(net, x, y, task, old, seed):
    before, past, classifier = old
    z, routes = net(x)
    current = net.readout(z).argmax(1)
    lost = (before == y) & (current != y)
    kept = (before == y) & (current == y)
    rng = torch.Generator().manual_seed(100*seed+task)

    def row(layer, head, method, pred, calls=0):
        good = pred == y
        return dict(seed=seed, task=task, layer=layer, head=head, method=method,
                    n=len(y), calls=calls, correct=good.sum().item(),
                    forgotten=lost.sum().item(), retained=kept.sum().item(),
                    repaired=(good & lost).sum().item(), harmed=(~good & kept).sum().item())

    yield row(-1, -1, 'current', current)
    yield row(-1, -1, 'old_classifier', classifier(z).argmax(1))
    yield row(-1, -1, 'old_seen', classifier(z)[:, :2*(task+1)].argmax(1))
    yield row(-1, -1, 'seen_classes', net.readout(z)[:, :2*(task+1)].argmax(1))
    for layer, (rank, score) in enumerate(routes):
        for h in range(HEADS):
            now = rank[:, h, :K]
            gap = score[:, h, K-1] - score[:, h, K]
            near = gap <= .01
            random_gate = near[torch.randperm(len(y), generator=rng)]
            swap = rank[:, h, [0, 1, 2, 3, 5]]
            for method, ids in [('noop', now), ('history', past[layer][0][:, h, :K]),
                                ('sixth', swap), ('near', torch.where(near[:, None], swap, now)),
                                ('random_gate', torch.where(random_gate[:, None], swap, now))]:
                alt, _ = net(x, {layer: {h: ids}})
                if method == 'noop':
                    torch.testing.assert_close(alt, z)
                yield row(layer, h, method, net.readout(alt).argmax(1),
                          (ids.sort(1).values != now.sort(1).values).any(1).sum().item())


def run(seed, capture=None):
    torch.manual_seed(seed)
    data = load_digits()
    x = torch.tensor(data.images, dtype=torch.float32)[:, None] / 16
    y = torch.tensor(data.target)
    tr, te = train_test_split(np.arange(len(y)), stratify=data.target,
                              random_state=seed, test_size=.3)
    net = TinyViT()
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    memory, snapshots = [], []
    for task in range(5):
        new = tr[data.target[tr] // 2 == task]
        pool = torch.tensor(new.tolist()+memory)
        for _ in range(12):
            for ix in pool[torch.randperm(len(pool))].split(64):
                opt.zero_grad()
                z, _ = net(x[ix])
                loss = nn.functional.cross_entropy(net.readout(z)[:, :2*(task+1)], y[ix])
                loss.backward()
                opt.step()
        for c in [2*task, 2*task+1]:
            memory.extend(new[data.target[new] == c][:24].tolist())
        if task < 4:
            with torch.no_grad():
                ix = te[data.target[te] // 2 == task]
                z, routes = net(x[ix])
                before = net.readout(z)[:, :2*(task+1)].argmax(1)
                snapshots.append((ix, (before, routes, copy.deepcopy(net.readout))))
    net.eval().requires_grad_(False)
    for task, (ix, old) in enumerate(snapshots):
        if capture is not None:
            capture(net, x[ix], y[ix], task, old[0], seed, ix)
            continue
        yield from probe(net, x[ix], y[ix], task, old, seed)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pd.DataFrame(row for seed in range(5) for row in run(seed)).to_csv('pilot.csv', index=False)
