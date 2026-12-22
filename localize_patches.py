"""Phase 4, Level 1: classical patch localizer (HOG + intensity per patch, per-class logistic regression).

Patches: 64x64, stride 32, on the 512px original-ratio PNGs (data/png512). Patches that would
cross the right/bottom edge are dropped, so a strip of < 32 px at those edges is never scored.
Features per patch (331): the 3x3 HOG blocks inside the patch, taken from one whole-image HOG
(9 orientations, 16 px cells, 2x2 blocks, L2-Hys); mean, std and 10/50/90% intensity quantiles;
and the patch centre's position (x/W, y/H).
Patch label (per class): a majority consensus box covers > 30% of the patch, or contains the box centre.
Training rows: from 'fit' images, all positive patches (capped per image) + random negative patches.
C: one value for all classes, chosen by patch-level macro AP on the selection images.
Heatmap: each 32 px cell gets the mean score of the (up to 4) patches covering it, then
threshold -> 4-connected components -> boxes, confidence = max cell score in the component.
Variants: heatmap alone, and heatmap multiplied by the image-level probability of the class
(baseline model: train OOF probabilities for selection images, saved tune predictions for tune).
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from common import near_duplicate_exclusions, N_CLASSES, SEED, fast_average_precision, write_json
from localization_common import (near_duplicate_map, save_grids, Stopwatch, apply_image_probability, boxes_by_image, decode_all, evaluate,
                                 load_inputs, require_image_probabilities, rect_labels, sample_rows,
                                 select_thresholds, selection_ids)

PATCH, STRIDE, HOG_CELL = 64, 32, 16


def patch_features(image):
    """image: float32 (H, W) in [0, 1]. Returns features (P, 331), rects (P, 4), grid shape, cell edges."""
    from skimage.feature import hog
    h, w = image.shape
    xs = np.arange(0, w - PATCH + 1, STRIDE)
    ys = np.arange(0, h - PATCH + 1, STRIDE)
    blocks = hog(image, orientations=9, pixels_per_cell=(HOG_CELL, HOG_CELL), cells_per_block=(2, 2),
                 block_norm='L2-Hys', feature_vector=False)
    span = PATCH // HOG_CELL - 1                       # 3 blocks per side inside a 64 px patch
    by, bx = ys // HOG_CELL, xs // HOG_CELL
    windows = np.lib.stride_tricks.sliding_window_view(blocks, (span, span), axis=(0, 1))
    hog_part = windows[np.ix_(by, bx)]                  # (ny, nx, 2, 2, 9, 3, 3)
    hog_part = hog_part.reshape(len(ys) * len(xs), -1)
    pixels = np.lib.stride_tricks.sliding_window_view(image, (PATCH, PATCH))[ys][:, xs]
    pixels = pixels.reshape(len(ys) * len(xs), -1)
    intensity = np.column_stack([pixels.mean(1), pixels.std(1), np.quantile(pixels, [.1, .5, .9], axis=1).T])
    gx, gy = np.meshgrid(xs, ys)
    position = np.column_stack([(gx.ravel() + PATCH / 2) / w, (gy.ravel() + PATCH / 2) / h])
    rects = np.column_stack([gx.ravel(), gy.ravel(), gx.ravel() + PATCH, gy.ravel() + PATCH]).astype(float)
    features = np.column_stack([hog_part, intensity, position]).astype(np.float32)
    x_edges = np.arange(len(xs) + 2) * STRIDE
    y_edges = np.arange(len(ys) + 2) * STRIDE
    return features, rects, (len(ys), len(xs)), (x_edges.astype(float), y_edges.astype(float))


def process_image(index, image_id, path, role, truth, max_positive, negatives):
    """Features + labels for one image. Fit images return only the sampled training rows.

    The sampling RNG is seeded per image, so results do not depend on --jobs.
    Seconds measure this image's feature extraction (in its worker process).
    """
    start = time.perf_counter()
    with Image.open(path) as opened:
        image = np.asarray(opened.convert('L'), dtype=np.float32) / 255
    features, rects, shape, edges = patch_features(image)
    seconds = time.perf_counter() - start
    labels = rect_labels(rects, *truth)
    if role == 'fit':
        rows = sample_rows(labels, np.random.default_rng([SEED, index]), max_positive, negatives)
        return image_id, role, (features[rows], labels[rows]), seconds
    return image_id, role, (features.astype(np.float16), labels, shape, edges), seconds


def patches_to_cells(scores, shape):
    """(P, 14) patch scores -> (14, ny+1, nx+1) cell heatmap; each cell = mean of covering patches."""
    ny, nx = shape
    grid = scores.T.reshape(N_CLASSES, ny, nx)
    total = np.zeros((N_CLASSES, ny + 1, nx + 1))
    count = np.zeros((ny + 1, nx + 1))
    for dy in (0, 1):
        for dx in (0, 1):
            total[:, dy:dy + ny, dx:dx + nx] += grid
            count[dy:dy + ny, dx:dx + nx] += 1
    return total / count


def fit_classifiers(x, y, C):
    from sklearn.linear_model import LogisticRegression
    models = []
    for c in range(N_CLASSES):
        if y[:, c].min() == y[:, c].max():
            models.append(float(y[:, c].mean()))
            continue
        models.append(LogisticRegression(C=C, max_iter=500, class_weight='balanced', random_state=SEED).fit(x, y[:, c]))
    return models


def score(models, x):
    return np.column_stack([np.full(len(x), m) if isinstance(m, float) else m.predict_proba(x)[:, 1] for m in models])


def patch_macro_ap(y, p):
    values = [fast_average_precision(y[:, c], p[:, c]) for c in range(N_CLASSES) if y[:, c].any()]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--output', default='results/phase4/level1')
    parser.add_argument('--selection-split', choices=['holdout', 'tune'], default='holdout')
    parser.add_argument('--holdout-fraction', type=float, default=.2)
    parser.add_argument('--c-grid', type=float, nargs='+', default=[.001, .01, .1])
    parser.add_argument('--c-search-rows', type=int, default=150000)
    parser.add_argument('--max-positive-per-image', type=int, default=64)
    parser.add_argument('--negatives-per-image', type=int, default=16)
    parser.add_argument('--image-probs', nargs='+',
                        default=['results/phase1/oof_baseline.npz', 'results/baseline/tuning_predictions.npz'])
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--jobs', type=int, default=1, help='parallel processes for patch features (results identical)')
    parser.add_argument('--limit-images', type=int, default=0, help='benchmarking only: a random subset of N images')
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    parser.add_argument('--save-grids', default=None,
                        help='also save raw select+tune heatmaps to this .npz (for the Phase 5 decoder comparison)')
    parser.add_argument('--split-seed', type=int, default=None,
                        help='Phase 6: re-split train+tune with this seed (7057 = original split)')
    parser.add_argument('--no-image-prob-variant', action='store_true',
                        help='Phase 6 re-splits only: no matching OOF probabilities exist, run the heatmap variant alone')
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    watch = Stopwatch()

    frame, roles, boxes, lookup, split_check = load_inputs(args)
    truth_by_image = boxes_by_image(boxes)
    ids = frame.image_id.tolist()
    if args.limit_images:   # benchmarking: a seeded random subset keeps fit / select / tune images
        keep = set(np.random.default_rng(SEED).choice(ids, min(args.limit_images, len(ids)), replace=False))
        ids = [i for i in ids if i in keep]
    # Stop early (before feature extraction) if the image-probability variant cannot run.
    probability = None if args.no_image_prob_variant else require_image_probabilities(
        args.image_probs, [i for i in ids if roles[i] != 'fit'])
    train_x, train_y = [], []
    kept = {}                                # select + tune images: full patch features for scoring
    tasks = [(k, i, str(lookup[i]), roles[i], truth_by_image.get(i, (np.zeros(0, int), np.zeros((0, 4)))),
              args.max_positive_per_image, args.negatives_per_image) for k, i in enumerate(ids)]
    if args.jobs > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=args.jobs, batch_size=32, return_as='generator')(delayed(process_image)(*t) for t in tasks)
    else:
        results = (process_image(*t) for t in tasks)
    for k, (image_id, role, payload, seconds) in enumerate(results):
        watch.seconds[f'features_{role}'] = watch.seconds.get(f'features_{role}', 0.) + seconds
        if role == 'fit':
            train_x.append(payload[0]); train_y.append(payload[1])
        else:
            kept[image_id] = payload
        if (k + 1) % 500 == 0:
            print(f'patch features {k + 1}/{len(ids)}', flush=True)
    x, y = np.concatenate(train_x), np.concatenate(train_y)
    del train_x, train_y
    report = dict(split_check=split_check, split_seed=args.split_seed, selection_split=args.selection_split,
                  leaky_selection=args.selection_split == 'tune',
                  images=dict(roles.loc[ids].value_counts().to_dict()), training_rows=int(len(x)),
                  training_positive_rows_by_class=y.sum(0).astype(int).tolist(), feature_count=int(x.shape[1]))

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x).astype(np.float32)
    select = selection_ids(roles.loc[ids], args.selection_split)
    sel_x = scaler.transform(np.concatenate([kept[i][0] for i in select]).astype(np.float32))
    sel_y = np.concatenate([kept[i][1] for i in select])
    search_rows = rng.choice(len(xs), min(args.c_search_rows, len(xs)), replace=False)
    search = []
    for C in args.c_grid:
        with watch(f'c_search_fit_C={C}'):
            models = fit_classifiers(xs[search_rows], y[search_rows], C)
        search.append(dict(C=C, rows=len(search_rows), selection_patch_macro_ap=patch_macro_ap(sel_y, score(models, sel_x))))
        print(json.dumps(search[-1]), flush=True)
    pd.DataFrame(search).to_csv(out / 'c_search.csv', index=False)
    best_C = max(search, key=lambda r: -1 if r['selection_patch_macro_ap'] is None else r['selection_patch_macro_ap'])['C']
    with watch('final_fit'):
        models = fit_classifiers(xs, y, best_C)
    del xs, x

    grids, edges, patch_scores, scoring_ids = {}, {}, {}, [i for i in ids if roles[i] != 'fit']
    for image_id in scoring_ids:
        features, labels, shape, edge = kept[image_id]
        with watch(f'scoring_{roles[image_id]}'):
            p = score(models, scaler.transform(features.astype(np.float32)))
            grids[image_id] = patches_to_cells(p, shape)
        patch_scores[image_id] = p
        edges[image_id] = edge
    tune_ids = [i for i in ids if roles[i] == 'tune']
    report['selection_patch_macro_ap_final'] = patch_macro_ap(sel_y, np.concatenate([patch_scores[i] for i in select]))
    report['tune_patch_macro_ap'] = patch_macro_ap(np.concatenate([kept[i][1] for i in tune_ids]),
                                                   np.concatenate([patch_scores[i] for i in tune_ids]))
    del kept, sel_x, patch_scores

    if args.save_grids:
        save_grids(args.save_grids, grids, edges, roles)
    variants = {'heatmap': grids}
    if probability is not None:
        variants['heatmap_x_image_prob'] = apply_image_probability(grids, probability)
    per_class, threshold_tables, summary = [], [], {}
    for name, variant in variants.items():
        with watch(f'threshold_selection_{name}'):
            thresholds, table = select_thresholds(variant, edges, boxes, select,
                                                  disabled=[c for c, m in enumerate(models) if isinstance(m, float)])
        threshold_tables.append(table.assign(variant=name, chosen=lambda t: t.threshold.isin(thresholds)))
        with watch(f'decoding_tune_{name}'):
            predictions = decode_all(variant, edges, thresholds, tune_ids)
        predictions.to_csv(out / f'tune_predictions_{name}.csv', index=False)
        table, s = evaluate(predictions, boxes, tune_ids, n_boot=args.n_boot, label=name)
        if args.split_seed is None:   # the audit's split labels only apply to the original split
            s['near_duplicate_sensitivity'] = near_duplicate_map(predictions, boxes, tune_ids,
                                                                 near_duplicate_exclusions('tune'))
        per_class.append(table)
        summary[name] = dict(**s, thresholds=[None if not np.isfinite(t) else float(t) for t in thresholds], tune_predicted_boxes=int(len(predictions)))
    pd.concat(per_class).to_csv(out / 'per_class.csv', index=False)
    pd.concat(threshold_tables).to_csv(out / 'threshold_selection.csv', index=False)

    model_path = out / 'patch_model.joblib'
    joblib.dump(dict(scaler=scaler, models=models, C=best_C, thresholds={k: v['thresholds'] for k, v in summary.items()},
                     patch=PATCH, stride=STRIDE), model_path)
    n_tune = max(len(tune_ids), 1)
    report.update(best_C=best_C, c_search=search, results=summary,
                  inference_ms_per_image=dict(features=watch.seconds.get('features_tune', 0) / n_tune * 1000,
                                              scoring=watch.seconds.get('scoring_tune', 0) / n_tune * 1000,
                                              decoding=watch.seconds.get('decoding_tune_heatmap', 0) / n_tune * 1000),
                  train_seconds=dict(features_fit_images=watch.seconds.get('features_fit', 0),
                                     c_search=sum(v for k, v in watch.seconds.items() if k.startswith('c_search')),
                                     final_fit=watch.seconds.get('final_fit', 0)),
                  model_bytes=model_path.stat().st_size,
                  parameters=int(sum(m.coef_.size + m.intercept_.size for m in models if not isinstance(m, float))),
                  stopwatch_seconds=watch.seconds, wall_clock_seconds=time.perf_counter() - started)
    report['inference_ms_per_image']['total'] = sum(report['inference_ms_per_image'].values())
    write_json(out / 'summary.json', report)
    print(json.dumps({k: report[k] for k in ['best_C', 'results', 'inference_ms_per_image', 'train_seconds', 'model_bytes']}, indent=2))


if __name__ == '__main__':
    main()
