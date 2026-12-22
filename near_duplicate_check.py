"""Pixel-level check of near-duplicate candidates from near_duplicates.py (images only; no labels or predictions).

dHash on chest X-rays is dominated by shared anatomy, so many unrelated images collide. For a sample of
candidate pairs at each Hamming distance (all distance-0 pairs), and for random image pairs as a reference,
compute on 64x64 grayscale thumbnails: Pearson correlation and mean absolute difference (0-1 scale).
Pairs with correlation >= the chosen threshold are listed for visual review. Does NOT change the partitions.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import SEED, load_split_assignments, write_json


def thumb(folder, image_id, cache):
    if image_id not in cache:
        with Image.open(Path(folder) / f'{image_id}.png') as im:
            a = np.asarray(im.convert('L').resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float64) / 255
        cache[image_id] = a.ravel()
    return cache[image_id]


def similarity(a, b):
    za, zb = a - a.mean(), b - b.mean()
    denom = np.sqrt((za ** 2).sum() * (zb ** 2).sum())
    return float((za * zb).sum() / denom) if denom > 0 else 1.0, float(np.abs(a - b).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', default='results/audit/near_duplicate_pairs.csv')
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--per-distance', type=int, default=500)
    parser.add_argument('--random-pairs', type=int, default=2000)
    parser.add_argument('--threshold', type=float, default=.98)
    parser.add_argument('--output', default='results/audit')
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(SEED)
    pairs = pd.read_csv(args.pairs)
    if args.per_distance > 0:
        sample = []
        for d, part in pairs.groupby('hamming_distance'):
            take = part if d == 0 else part.sample(min(args.per_distance, len(part)), random_state=SEED)
            sample.append(take.assign(sampled_from=len(part)))
        sample = pd.concat(sample)
    else:                                   # --per-distance 0: check every candidate pair (vectorised)
        sample = pairs.assign(sampled_from=pairs.groupby('hamming_distance').image_id_a.transform('size'))
    ids = load_split_assignments(args.partitions)
    a, b = rng.integers(0, len(ids), (2, args.random_pairs))
    keep = a != b
    random = pd.DataFrame(dict(image_id_a=ids.image_id.to_numpy()[a[keep]], split_a=ids.split.to_numpy()[a[keep]],
                               image_id_b=ids.image_id.to_numpy()[b[keep]], split_b=ids.split.to_numpy()[b[keep]],
                               hamming_distance=-1))
    cache = {}
    needed = pd.unique(np.r_[sample.image_id_a, sample.image_id_b, random.image_id_a, random.image_id_b])
    index = {i: k for k, i in enumerate(needed)}
    raw = np.stack([thumb(args.images, i, cache) for i in needed]).astype(np.float32)
    centred = raw - raw.mean(1, keepdims=True)
    unit = centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12)
    for frame in (sample, random):
        a_idx = frame.image_id_a.map(index).to_numpy()
        b_idx = frame.image_id_b.map(index).to_numpy()
        corr, mad = np.empty(len(frame)), np.empty(len(frame))
        for s in range(0, len(frame), 20000):          # chunked to bound memory
            ia, ib = a_idx[s:s + 20000], b_idx[s:s + 20000]
            corr[s:s + 20000] = (unit[ia] * unit[ib]).sum(1)
            mad[s:s + 20000] = np.abs(raw[ia] - raw[ib]).mean(1)
        frame['pixel_correlation'] = corr
        frame['mean_abs_difference'] = mad
    sample['cross_split'] = sample.split_a != sample.split_b
    rows = []
    for d, part in sample.groupby('hamming_distance'):
        rows.append(dict(hamming_distance=int(d), candidate_pairs=int(part.sampled_from.iloc[0]), checked=len(part),
                         median_correlation=float(part.pixel_correlation.median()),
                         share_correlation_ge_threshold=float((part.pixel_correlation >= args.threshold).mean()),
                         median_mean_abs_difference=float(part.mean_abs_difference.median())))
    rows.append(dict(hamming_distance='random pairs (reference)', candidate_pairs=None, checked=len(random),
                     median_correlation=float(random.pixel_correlation.median()),
                     share_correlation_ge_threshold=float((random.pixel_correlation >= args.threshold).mean()),
                     median_mean_abs_difference=float(random.mean_abs_difference.median())))
    summary = pd.DataFrame(rows)
    summary.to_csv(Path(args.output) / 'near_duplicate_pixel_check.csv', index=False)
    sample['involves_evaluation'] = (sample.split_a == 'evaluation') | (sample.split_b == 'evaluation')
    sensitivity = {f'>= {t}': dict(pairs=int((sample.pixel_correlation >= t).sum()),
                                   cross_split=int(((sample.pixel_correlation >= t) & sample.cross_split).sum()),
                                   involving_evaluation=int(((sample.pixel_correlation >= t) & sample.involves_evaluation).sum()))
                   for t in [.90, .93, .95, .97, .98]}
    sample[sample.cross_split].nlargest(50, 'pixel_correlation').to_csv(
        Path(args.output) / 'near_duplicate_top_cross_split_pairs.csv', index=False)
    flagged = sample[sample.pixel_correlation >= args.threshold].sort_values('pixel_correlation', ascending=False)
    flagged.to_csv(Path(args.output) / 'near_duplicate_high_similarity_pairs.csv', index=False)
    report = dict(method='64x64 bilinear thumbnails of data/processed/images; Pearson correlation and mean absolute difference',
                  threshold=args.threshold, summary=rows, threshold_sensitivity=sensitivity,
                  pairs_checked=int(len(sample)), all_pairs_checked=args.per_distance == 0,
                  high_similarity_pairs_in_sample=int(len(flagged)),
                  high_similarity_cross_split=int(flagged.cross_split.sum()),
                  high_similarity_involving_evaluation=int(((flagged.split_a == 'evaluation') | (flagged.split_b == 'evaluation')).sum()),
                  partitions_modified=False, wall_clock_seconds=time.perf_counter() - started)
    write_json(Path(args.output) / 'near_duplicate_pixel_check.json', report)
    print(summary.to_string())
    print(json.dumps({k: v for k, v in report.items() if k != 'summary'}, indent=2))


if __name__ == '__main__':
    main()
