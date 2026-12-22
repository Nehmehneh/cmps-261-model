"""Phase 0: reload both saved models, predict on tune, compare with stored tuning predictions.

Also caches baseline HOG+intensity features for train+tune to results/baseline/hog_features.npz
(same row order as load_partitions) so later phases never recompute them. The transfer model
reuses results/transfer/frozen_features.npz; it is re-extracted with the *saved* encoder only
if the cache is missing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from common import ROOT, SplitMismatchError, load_partitions, timer, verify_split, write_json, LABEL_COLUMNS

TOLERANCE = 1e-5


def load_or_build_hog(frame, images, cache, timings):
    if cache.exists():
        saved = np.load(cache)
        if not np.array_equal(saved['ids'], frame.image_id.to_numpy(dtype=str)):
            raise ValueError(f'{cache} does not match the fixed train+tune partitions')
        timings['hog_features_from_cache'] = True
        return saved['x']
    from train_baseline import features  # needs scikit-image
    with timer(timings, 'hog_feature_seconds'):
        x = np.stack([features(Path(images) / f'{i}.png', 'hog_intensity') for i in frame.image_id])
    np.savez_compressed(cache, x=x, ids=frame.image_id.to_numpy(dtype=str),
                        feature_seconds=timings['hog_feature_seconds'], mode='hog_intensity',
                        splits=frame.split.to_numpy(dtype=str))
    timings['hog_features_from_cache'] = False
    return x


def load_or_build_frozen(frame, images, cache, bundle, timings):
    if cache.exists():
        saved = np.load(cache)
        if not np.array_equal(saved['ids'], frame.image_id.to_numpy()):
            raise ValueError('Cached features do not match fixed partitions')
        timings['frozen_features_from_cache'] = True
        return saved['x']
    from torchvision.models import mobilenet_v3_small
    from train_transfer import encode_images
    backbone = mobilenet_v3_small(weights=None)
    encoder = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    encoder.load_state_dict(bundle['encoder'])
    encoder.eval()
    with timer(timings, 'frozen_feature_seconds'):
        x = encode_images(frame.image_id, images, encoder)
    np.savez_compressed(cache, x=x, ids=frame.image_id.to_numpy(dtype=str),
                        feature_seconds=timings['frozen_feature_seconds'])
    timings['frozen_features_from_cache'] = False
    return x


def compare(name, p_new, stored, tune_ids):
    if not np.array_equal(stored['image_ids'], tune_ids):
        raise ValueError(f'{name}: tune image order differs from stored predictions')
    diff = float(np.max(np.abs(p_new - stored['p'])))
    return dict(max_abs_difference=diff, passed=diff < TOLERANCE, n_images=len(p_new))


def model_load_checks():
    """Checks that need no data: both saved models deserialize with the installed libraries."""
    out = {}
    # joblib (pickle) is acceptable here: this is the project's own model file, written by train_baseline.py.
    bundle = joblib.load(ROOT / 'results/baseline/classical_baseline.joblib')
    stored = np.load(ROOT / 'results/baseline/tuning_predictions.npz')
    out['baseline'] = dict(loaded=True, n_class_models=len(bundle['models']), selection=bundle['selection'],
                           thresholds_match_stored=bool(np.allclose(bundle['thresholds'], stored['thresholds'])))
    t = torch.load(ROOT / 'results/transfer/transfer_model.pt', map_location='cpu', weights_only=True)
    out['transfer'] = dict(loaded=True, head_shape=list(t['head']['weight'].shape), selection=t['selection'])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--output', default='results/phase0')
    parser.add_argument('--hog-cache', default=str(ROOT / 'results/baseline/hog_features.npz'))
    parser.add_argument('--frozen-cache', default=str(ROOT / 'results/transfer/frozen_features.npz'))
    args = parser.parse_args()
    start = time.perf_counter()
    result = dict(tolerance=TOLERANCE, model_load_checks=model_load_checks())
    destination = Path(args.output) / 'reproduction_check.json'
    frozen_cache, hog_cache = Path(args.frozen_cache), Path(args.hog_cache)
    missing = [p for p in [args.partitions] if not Path(p).exists()]
    images_needed = not hog_cache.exists() or not frozen_cache.exists()
    if images_needed and not Path(args.images).exists():
        missing.append(args.images)
    if missing:
        result.update(status='not_run', reason='required inputs missing', missing=missing,
                      wall_clock_seconds=time.perf_counter() - start)
        write_json(destination, result)
        print(json.dumps(result, indent=2))
        sys.exit(2)

    timings = {}
    frame = load_partitions(args.partitions)
    # Gate: the partitions must reproduce the split the saved models were tuned on, before anything else runs.
    try:
        result['split_check'] = verify_split(frame)
    except SplitMismatchError as error:
        result.update(status='split_mismatch', reason=str(error), wall_clock_seconds=time.perf_counter() - start)
        write_json(destination, result)
        print(json.dumps(result, indent=2))
        sys.exit(3)
    if images_needed:
        absent = [i for i in frame.image_id if not (Path(args.images) / f'{i}.png').exists()]
        if absent:
            result.update(status='not_run', reason=f'{len(absent)} train/tune images missing from {args.images}',
                          missing_examples=absent[:5], wall_clock_seconds=time.perf_counter() - start)
            write_json(destination, result)
            print(json.dumps(result, indent=2))
            sys.exit(2)
    tune = frame.split.eq('tune').to_numpy()
    tune_ids = frame.loc[tune, 'image_id'].to_numpy(dtype=str)

    from train_baseline import predict
    bundle = joblib.load(ROOT / 'results/baseline/classical_baseline.joblib')
    x = load_or_build_hog(frame, args.images, hog_cache, timings)
    with timer(timings, 'baseline_tune_inference_seconds'):
        p_base = predict(bundle['models'], x[tune])
    stored = np.load(ROOT / 'results/baseline/tuning_predictions.npz')
    result['baseline'] = compare('baseline', p_base, stored, tune_ids)
    result['baseline']['labels_match_partitions'] = bool(np.array_equal(stored['y'], frame.loc[tune, LABEL_COLUMNS].to_numpy()))

    t = torch.load(ROOT / 'results/transfer/transfer_model.pt', map_location='cpu', weights_only=True)
    xf = load_or_build_frozen(frame, args.images, frozen_cache, t, timings)
    head = nn.Linear(xf.shape[1], 14)
    head.load_state_dict(t['head'])
    head.eval()
    mean, std = t['feature_mean'].numpy(), t['feature_std'].numpy()
    with timer(timings, 'transfer_tune_inference_seconds'), torch.inference_mode():
        p_tr = torch.sigmoid(head(torch.from_numpy((xf[tune] - mean) / std))).numpy()
    result['transfer'] = compare('transfer', p_tr, np.load(ROOT / 'results/transfer/tuning_predictions.npz'), tune_ids)

    result.update(status='passed' if result['baseline']['passed'] and result['transfer']['passed'] else 'failed',
                  timings=timings, wall_clock_seconds=time.perf_counter() - start)
    write_json(destination, result)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
