"""Generate paired support masks. No labels or class votes enter selection."""
import numpy as np


def masks(current, history, rng, draws=100):
    if current.shape != history.shape or current.ndim != 2 or draws < 1:
        raise ValueError("Expected paired image-by-slot masks and positive draws")
    shared = current & history
    count = shared.sum(1)[:, None, None]
    yield 'historical', history[:, None]
    yield 'shared', shared[:, None]
    yield 'union', (current | history)[:, None]
    # Columns are in descending order of final score.
    priority = rng.random((len(current), draws, current.shape[1]))
    rank = (priority + current[:, None]).argsort(2).argsort(2)
    k = current.sum(1)[:, None, None]
    add = rank < (k - count)
    yield 'count', (rank >= current.shape[1] - count) | add
    yield 'top', (np.arange(current.shape[1]) < count) | add
    yield 'shared_random', shared[:, None] | add
    blocked = current | history
    if np.any((~blocked).sum(1) < (k-count).ravel()):
        raise ValueError('Too few slots outside the union')
    outside = (priority + blocked[:, None]).argsort(2).argsort(2)
    yield 'exclusive', shared[:, None] | (outside < k-count)
    # Keep each historical-only weight but permute the vote vectors outside C.
    # The caller performs this separate intervention on the readout.


def compare(s, values, now, old, rng, draws=100):
    rank = (-s).argsort(1)
    current = np.arange(s.shape[1])[None, :] < now.shape[1]
    current = np.broadcast_to(current, s.shape)
    assert np.array_equal(rank[:, :now.shape[1]], now)
    history = (rank[:, :, None] == old[:, None]).any(2)
    weights = np.exp(np.take_along_axis(s, rank, 1))
    votes = values / np.maximum(1, values.sum(1, keepdims=True))
    contribution = weights[:, :, None] * votes[rank]
    for name, mask in masks(current, history, rng, draws):
        prediction = (mask.astype(float) @ contribution).argmax(2)
        reads = mask.sum(2)
        # Zero shared IDs means no prediction. Report it as missing.
        yield name, np.where(reads, prediction, -1), reads
    k = now.shape[1]
    outside = votes[rank[:, k:]]
    shared = (history[:, None, :k] @ contribution[:, :k])[:, 0]
    w = weights[:, k:] * history[:, k:]
    perm = rng.random((len(s), draws, w.shape[1])).argsort(2)
    shuffled = np.take_along_axis(w[:, None], perm, axis=2)
    yield 'fixed_weights', (shared[:, None] + shuffled @ outside).argmax(2), np.full((len(s), 1), k)
