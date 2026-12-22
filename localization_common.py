"""Shared pieces for the Phase 4 localizers (Level 1 patches, Level 2 feature map).

All boxes are in PNG pixel coordinates of the 512px original-ratio release (see consensus_boxes.py).

Selection (C / epoch and per-class heatmap threshold) uses a held-out 20% of TRAIN images by default
(stratified on any_abnormality, seed 7057), so tune is scored by a model whose choices were not made
on tune. `--selection-split tune` reproduces "tune on tune"; its outputs are labelled leaky.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from common import CLASS_NAMES, N_CLASSES, SEED, load_partitions, resplit, verify_split
from localization_metrics import ap_from_flags, bootstrap_detection_ap, match_detections

COORDS = ['x_min', 'y_min', 'x_max', 'y_max']
LOW_BOX_SUPPORT = 10
THRESHOLD_QUANTILES = [.5, .75, .9, .95, .98, .99, .995, .998, .999]


# ---------------------------------------------------------------- data

def load_inputs(args):
    """Partitions (train+tune), split roles, majority boxes, and the PNG lookup."""
    frame = load_partitions(args.partitions)
    split_check = 'skipped (synthetic test)' if args.skip_split_check else verify_split(frame)
    if getattr(args, 'split_seed', None) is not None:      # Phase 6 split sensitivity (original split verified first)
        frame = resplit(frame, args.split_seed)
    roles = selection_roles(frame, args.selection_split, args.holdout_fraction)
    boxes = pd.read_csv(args.boxes)
    boxes = boxes[boxes.image_id.isin(frame.image_id)]
    lookup = {p.stem: p for p in Path(args.png).rglob('*.png')}
    missing = [i for i in frame.image_id if i not in lookup]
    if missing:
        raise FileNotFoundError(f'{len(missing)} PNGs missing from {args.png}, e.g. {missing[:3]}')
    return frame, roles, boxes, lookup, split_check


def selection_roles(frame, selection_split, holdout_fraction=.2):
    """image_id -> 'fit' | 'select' | 'tune'. With selection_split='tune', tune is both select and report."""
    from sklearn.model_selection import train_test_split
    train = frame[frame.split.eq('train')]
    roles = pd.Series('tune', index=frame.image_id[frame.split.eq('tune')])
    if selection_split == 'holdout':
        fit, select = train_test_split(train.image_id, test_size=holdout_fraction, random_state=SEED,
                                       stratify=train.any_abnormality)
        roles = pd.concat([roles, pd.Series('fit', index=fit), pd.Series('select', index=select)])
    else:
        roles = pd.concat([roles, pd.Series('fit', index=train.image_id)])
    return roles


def selection_ids(roles, selection_split):
    return roles.index[roles.eq('select' if selection_split == 'holdout' else 'tune')].tolist()


def require_image_probabilities(paths, ids):
    """Load image-level probabilities for `ids` or stop with a clear message (checked before any heavy work)."""
    missing_files = [str(p) for p in paths if not Path(p).exists()]
    if missing_files:
        raise SystemExit(
            f'Image-level probabilities missing: {missing_files}. The heatmap_x_image_prob variant needs the '
            'Phase 1 out-of-fold predictions for the train-holdout images. Run first:\n'
            '    python src\\phase1_evaluation.py oof')
    try:
        return load_image_probabilities(paths, ids)
    except KeyError as error:
        raise SystemExit(f'Image-level probability files do not cover the selection/tune images: {error}. '
                         'Re-run python src\\phase1_evaluation.py oof on the current partitions.')


def load_image_probabilities(paths, ids):
    """image_id -> (14,) image-level probability, from one or more npz files with image_ids and p."""
    table = {}
    for path in paths:
        saved = np.load(path)
        table.update(zip(saved['image_ids'].astype(str), saved['p'].astype(float)))
    missing = [i for i in ids if i not in table]
    if missing:
        raise KeyError(f'{len(missing)} images lack image-level probabilities, e.g. {missing[:3]}')
    return {i: table[i] for i in ids}


def boxes_by_image(boxes):
    grouped = {}
    for image_id, part in boxes.groupby('image_id'):
        grouped[image_id] = (part.class_id.to_numpy(dtype=int), part[COORDS].to_numpy(dtype=float))
    return grouped


# ---------------------------------------------------------------- labels

def rect_labels(rects, classes, boxes, overlap=.3):
    """(R, 14) bool: rect positive for a class if a box covers > overlap of the rect area or its centre lies inside."""
    labels = np.zeros((len(rects), N_CLASSES), dtype=bool)
    if len(boxes) == 0:
        return labels
    lo = np.maximum(rects[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(rects[:, None, 2:], boxes[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(axis=2)
    area = ((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1]))[:, None]
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    inside = ((centre[None, :, 0] >= rects[:, None, 0]) & (centre[None, :, 0] < rects[:, None, 2])
              & (centre[None, :, 1] >= rects[:, None, 1]) & (centre[None, :, 1] < rects[:, None, 3]))
    hit = (inter / area > overlap) | inside
    for c in np.unique(classes):
        labels[:, c] = hit[:, classes == c].any(axis=1)
    return labels


def sample_rows(labels, rng, max_positive, negatives):
    """Indices of rows to keep for training: positives (capped) + random all-negative rows."""
    positive = np.flatnonzero(labels.any(axis=1))
    negative = np.flatnonzero(~labels.any(axis=1))
    if len(positive) > max_positive:
        positive = rng.choice(positive, max_positive, replace=False)
    if len(negative) > negatives:
        negative = rng.choice(negative, negatives, replace=False)
    return np.sort(np.r_[positive, negative]).astype(int)


# ---------------------------------------------------------------- decoding

def decode_grid(scores, x_edges, y_edges, threshold):
    """Threshold a (R, C) heatmap, 4-connected components -> boxes (x0, y0, x1, y1, max score)."""
    mask = scores >= threshold
    if not mask.any():
        return []
    labelled, count = ndimage.label(mask)
    out = []
    for k, (rows, cols) in enumerate(ndimage.find_objects(labelled), start=1):
        component = labelled[rows, cols] == k
        out.append((x_edges[cols.start], y_edges[rows.start], x_edges[cols.stop], y_edges[rows.stop],
                    float(scores[rows, cols][component].max())))
    return out


def decode_all(grids, edges, thresholds, ids, classes=range(N_CLASSES)):
    """grids[id]: (14, R, C); edges[id]: (x_edges, y_edges). Returns a predictions DataFrame."""
    rows = []
    for image_id in ids:
        x_edges, y_edges = edges[image_id]
        for c in classes:
            for box in decode_grid(grids[image_id][c], x_edges, y_edges, thresholds[c]):
                rows.append((image_id, c, *box))
    return pd.DataFrame(rows, columns=['image_id', 'class_id', *COORDS, 'confidence'])


def apply_image_probability(grids, image_probability):
    return {i: g * image_probability[i][:, None, None] for i, g in grids.items()}


def select_thresholds(grids, edges, truth, ids, iou_threshold=.4, disabled=()):
    """Per class, the candidate threshold (quantiles of that class's cell scores) maximising box AP.

    `disabled` classes (no training positives) get an infinite threshold: they emit no boxes.
    If no candidate has a defined AP (no selection boxes), the highest candidate is kept and logged.
    """
    chosen, table = np.ones(N_CLASSES), []
    # Only the selection images' boxes may count in the recall denominator (fixed 13 Nov: previously all
    # train+tune boxes were counted, which distorted the AP criterion).
    truth = truth[truth.image_id.isin(ids)]
    stacked = np.concatenate([grids[i].reshape(N_CLASSES, -1) for i in ids], axis=1)
    for c in range(N_CLASSES):
        if c in disabled:
            chosen[c] = np.inf
            table.append(dict(class_id=c, threshold=np.inf, selection_ap=None, predicted_boxes=0,
                              note='no training positives'))
            continue
        candidates = np.unique(np.quantile(stacked[c], THRESHOLD_QUANTILES))
        best = (-1., candidates[-1])
        for t in candidates:
            predictions = decode_all(grids, edges, {c: t}, ids, classes=[c])
            m = match_detections(predictions, truth, iou_threshold, classes=[c])[c]
            ap = ap_from_flags(m['tp'], total_gt=sum(m['gt_per_image'].values()))
            table.append(dict(class_id=c, threshold=float(t), selection_ap=ap, predicted_boxes=len(predictions)))
            if ap is not None and ap > best[0]:
                best = (ap, t)
        chosen[c] = best[1]
    return chosen, pd.DataFrame(table)


# ---------------------------------------------------------------- evaluation

def evaluate(predictions, truth, ids, n_boot=1000, ious=(.4, .5), label=''):
    """Per-class AP + mAP with bootstrap 95% CIs (images resampled), at each IoU threshold."""
    truth = truth[truth.image_id.isin(ids)]
    support = truth.class_id.value_counts().reindex(range(N_CLASSES), fill_value=0)
    per_class, summary = [], {}
    for threshold in ious:
        matches = match_detections(predictions, truth, threshold)
        boot = bootstrap_detection_ap(matches, ids, n_boot=n_boot, seed=SEED)
        points = []
        for c in range(N_CLASSES):
            total = sum(matches[c]['gt_per_image'].values())
            ap = ap_from_flags(matches[c]['tp'], total_gt=total)
            points.append(np.nan if ap is None else ap)
            finite = boot[:, c][np.isfinite(boot[:, c])]
            per_class.append(dict(variant=label, iou_threshold=threshold, class_id=c, class_name=CLASS_NAMES[c],
                                  tune_boxes=int(support[c]), low_box_support=bool(support[c] < LOW_BOX_SUPPORT),
                                  predicted_boxes=int(len(matches[c]['tp'])), average_precision=ap,
                                  ap_ci_low=float(np.quantile(finite, .025)) if len(finite) else None,
                                  ap_ci_high=float(np.quantile(finite, .975)) if len(finite) else None))
        points = np.array(points)
        macro = np.nanmean(boot, axis=1)
        enough = (support.to_numpy() >= LOW_BOX_SUPPORT) & np.isfinite(points)
        summary[f'iou_{threshold}'] = dict(
            mAP=float(np.nanmean(points)) if np.isfinite(points).any() else None,
            mAP_ci=[float(np.nanquantile(macro, .025)), float(np.nanquantile(macro, .975))] if np.isfinite(macro).any() else None,
            mAP_excluding_low_box_support=float(points[enough].mean()) if enough.any() else None,
            classes_with_boxes=int(np.isfinite(points).sum()))
    return pd.DataFrame(per_class), summary


def save_grids(path, grids, edges, roles):
    """Store raw heatmaps (14, R, C) and cell edges per image as flat arrays + offsets (plain npz, no pickle)."""
    ids = list(grids)
    shapes = np.array([grids[i].shape[1:] for i in ids], dtype=np.int32)
    scores = np.concatenate([grids[i].ravel() for i in ids]).astype(np.float32)
    x_edges = np.concatenate([edges[i][0] for i in ids]).astype(np.float64)
    y_edges = np.concatenate([edges[i][1] for i in ids]).astype(np.float64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.array(ids, dtype=str), roles=np.array([roles[i] for i in ids], dtype=str),
                        shapes=shapes, scores=scores, x_edges=x_edges, y_edges=y_edges)


def load_grids(path):
    """Inverse of save_grids: (grids, edges, roles) dicts keyed by image_id."""
    saved = np.load(path)
    # Read each array once: indexing an NpzFile re-reads (and decompresses) the whole array on every access.
    scores, x_all, y_all = saved['scores'], saved['x_edges'], saved['y_edges']
    grids, edges, roles = {}, {}, {}
    s = xe = ye = 0
    for image_id, role, (r, c) in zip(saved['ids'], saved['roles'], saved['shapes']):
        n = N_CLASSES * r * c
        grids[image_id] = scores[s:s + n].reshape(N_CLASSES, r, c)
        edges[image_id] = (x_all[xe:xe + c + 1], y_all[ye:ye + r + 1])
        roles[image_id] = role
        s, xe, ye = s + n, xe + c + 1, ye + r + 1
    return grids, edges, roles


def near_duplicate_map(predictions, truth, ids, excluded, ious=(.4, .5)):
    """mAP (point estimates) on all `ids` and without the `excluded` near-duplicate images."""
    out = dict(excluded_images=int(len(set(excluded) & set(ids))))
    reduced = [i for i in ids if i not in set(excluded)]
    for threshold in ious:
        for name, subset in [('all', ids), ('without_near_duplicates', reduced)]:
            t = truth[truth.image_id.isin(subset)]
            matches = match_detections(predictions[predictions.image_id.isin(subset)], t, threshold)
            aps = [ap_from_flags(matches[c]['tp'], total_gt=sum(matches[c]['gt_per_image'].values())) for c in range(N_CLASSES)]
            aps = [a for a in aps if a is not None]
            out[f'mAP_iou_{threshold}_{name}'] = float(np.mean(aps)) if aps else None
        a, b = out[f'mAP_iou_{threshold}_all'], out[f'mAP_iou_{threshold}_without_near_duplicates']
        out[f'delta_mAP_iou_{threshold}'] = None if a is None or b is None else b - a
    return out


class Stopwatch:
    """Accumulates wall-clock seconds per key across many calls."""
    def __init__(self):
        self.seconds = {}

    def __call__(self, key):
        watch = self

        class _Block:
            def __enter__(self):
                self.start = time.perf_counter()

            def __exit__(self, *exc):
                watch.seconds[key] = watch.seconds.get(key, 0.) + time.perf_counter() - self.start
        return _Block()
