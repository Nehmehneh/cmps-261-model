"""Near-duplicate audit with 64-bit difference hashes (numpy + PIL only).

Uses image IDs and split names only (no labels, no predictions), so reading the
evaluation split's assignment does not break the evaluation lock.

Search: multi-index hashing. With a radius of r bits, split the 64 bits into r+1
bands; by pigeonhole any pair within distance r agrees exactly on at least one band.
Candidates are pairs sharing a band value; exact Hamming distance is then checked.
Does NOT modify image_partitions.csv.
"""
import argparse
import json
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import load_split_assignments, write_json

SPLITS = ['train', 'tune', 'evaluation']


def dhash(path, size=8):
    """Horizontal difference hash: resize to (size+1) x size grayscale, compare neighbours -> size*size bits."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('L').resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    return np.uint64(int(''.join('1' if b else '0' for b in bits), 2))


def popcount64(values):
    values = values.astype(np.uint64)
    count = np.zeros(values.shape, dtype=np.int64)
    for shift in range(0, 64, 8):
        count += _BYTE_POPCOUNT[((values >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.int64)]
    return count


_BYTE_POPCOUNT = np.array([bin(i).count('1') for i in range(256)], dtype=np.int64)


def near_pairs(hashes, radius=4):
    """All (i, j, distance) with i < j and Hamming distance <= radius, via banded buckets."""
    n = len(hashes)
    bands = radius + 1
    widths = [64 // bands + (1 if b < 64 % bands else 0) for b in range(bands)]
    keys, start, stats = [], 0, []
    for width in widths:
        band = (hashes >> np.uint64(start)) & np.uint64((1 << width) - 1)
        start += width
        order = np.argsort(band, kind='mergesort')
        sorted_band = band[order]
        cuts = np.flatnonzero(np.diff(sorted_band)) + 1
        largest = 0
        for group in np.split(order, cuts):
            if len(group) < 2:
                continue
            largest = max(largest, len(group))
            a, b = np.triu_indices(len(group), k=1)
            i, j = np.minimum(group[a], group[b]), np.maximum(group[a], group[b])
            keys.append(i.astype(np.int64) * n + j)
        stats.append(dict(bits=width, largest_bucket=int(largest)))
    if not keys:
        return np.empty((0, 3), dtype=np.int64), stats, 0
    keys = np.unique(np.concatenate(keys))
    i, j = keys // n, keys % n
    distance = popcount64(hashes[i] ^ hashes[j])
    keep = distance <= radius
    return np.column_stack([i[keep], j[keep], distance[keep]]), stats, int(len(keys))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--output', default='results/audit')
    parser.add_argument('--radius', type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    table = load_split_assignments(args.partitions)
    ids = table.image_id.to_numpy(dtype=str)
    splits = table.split.to_numpy(dtype=str)
    t = time.perf_counter()
    hashes = np.empty(len(ids), dtype=np.uint64)
    for k, image_id in enumerate(ids):
        hashes[k] = dhash(Path(args.images) / f'{image_id}.png')
        if (k + 1) % 2000 == 0:
            print(f'Hashed {k + 1}/{len(ids)}', flush=True)
    hash_seconds = time.perf_counter() - t
    t = time.perf_counter()
    pairs, band_stats, candidates = near_pairs(hashes, args.radius)
    search_seconds = time.perf_counter() - t

    frame = pd.DataFrame(dict(image_id_a=ids[pairs[:, 0]], split_a=splits[pairs[:, 0]],
                              image_id_b=ids[pairs[:, 1]], split_b=splits[pairs[:, 1]],
                              hamming_distance=pairs[:, 2]))
    frame['cross_split'] = frame.split_a != frame.split_b
    frame['split_pair'] = [' - '.join(sorted((a, b), key=SPLITS.index)) for a, b in zip(frame.split_a, frame.split_b)]
    frame.sort_values(['hamming_distance', 'split_pair', 'image_id_a'], inplace=True)
    frame.to_csv(output / 'near_duplicate_pairs.csv', index=False)

    by_split_pair = {' - '.join(p): int((frame.split_pair == ' - '.join(p)).sum())
                     for p in combinations_with_replacement(SPLITS, 2)}
    involved = pd.unique(np.r_[frame.image_id_a, frame.image_id_b])
    report = dict(
        method=f'64-bit dHash (9x8 grayscale, Lanczos) from {args.images}; Hamming radius {args.radius}; '
               f'multi-index search with {args.radius + 1} exact-match bands',
        images_hashed=len(ids), split_sizes=table.split.value_counts().to_dict(),
        exact_hash_collisions=int((frame.hamming_distance == 0).sum()),
        pairs_total=int(len(frame)), pairs_by_split_pair=by_split_pair,
        pairs_within_split=int((~frame.cross_split).sum()), pairs_cross_split=int(frame.cross_split.sum()),
        pairs_involving_evaluation=int(((frame.split_a == 'evaluation') | (frame.split_b == 'evaluation')).sum()),
        pairs_by_distance={int(d): int(c) for d, c in frame.hamming_distance.value_counts().sort_index().items()},
        cross_split_pairs_by_distance={int(d): int(c) for d, c in
                                       frame[frame.cross_split].hamming_distance.value_counts().sort_index().items()},
        images_in_any_pair=int(len(involved)),
        candidate_pairs_checked=candidates, band_stats=band_stats,
        partitions_modified=False,
        note='A small dHash distance flags candidates only; pairs need visual review before any split change.',
        hash_seconds=hash_seconds, search_seconds=search_seconds,
        wall_clock_seconds=time.perf_counter() - started)
    write_json(output / 'near_duplicates.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
