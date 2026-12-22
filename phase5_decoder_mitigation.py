"""Phase 5 mitigation: a peak decoder for both localizers, reported as before vs after (main Phase 4 numbers unchanged).

Before: the Phase 4 decoder (threshold -> 4-connected components -> bounding box), re-applied to the same saved
        heatmaps with the Phase 4 thresholds (checked to reproduce the Phase 4 mAP).
After:  peak decoder. Every local maximum of a class heatmap (3x3 neighbourhood) becomes a box of that class's
        typical size (median width and height of the class's majority boxes on the 'fit' train images, relative to
        image size), centred on the peak cell, clipped to the image; confidence = the peak score. Per class, the
        minimum peak score (quantiles of the class's cell scores, or none) and the maximum boxes per image are chosen
        by AP@0.4 on the 20% train holdout, as in Phase 4. Nothing is chosen on tune.
Both decoders run on both levels and both variants (heatmap; heatmap x image probability), on identical heatmaps.
Paired bootstrap (1,000 tune-image resamples, the same resamples for every method) gives CIs for after - before and
for each localizer - the location prior.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from common import CLASS_NAMES, N_CLASSES, ROOT, SEED, load_partitions, near_duplicate_exclusions, verify_split, write_json
from localization_common import (COORDS, decode_all, evaluate, load_grids, near_duplicate_map, require_image_probabilities,
                                 selection_roles)
from localization_metrics import ap_from_flags, bootstrap_detection_ap, iou, match_detections

PEAK_QUANTILES = [None, .5, .75, .9, .95, .98, .99]
MAX_BOXES = [1, 2, 3, 5]


def typical_sizes(boxes, roles):
    fit = boxes[boxes.image_id.map(roles).eq('fit')]
    rel_w = (fit.x_max - fit.x_min) / fit.width
    rel_h = (fit.y_max - fit.y_min) / fit.height
    table = pd.DataFrame(dict(class_id=fit.class_id, w=rel_w, h=rel_h)).groupby('class_id').median()
    return table.reindex(range(N_CLASSES)), fit.class_id.value_counts().reindex(range(N_CLASSES), fill_value=0)


def image_peaks(grid, x_edges, y_edges, size, width, height):
    """Per class: (scores desc, boxes) for every local maximum of the heatmap."""
    out = []
    for c in range(N_CLASSES):
        g = grid[c]
        if np.isnan(size.loc[c]).any():
            out.append((np.zeros(0), np.zeros((0, 4))))
            continue
        peak = (g == ndimage.maximum_filter(g, size=3, mode='constant', cval=-np.inf))
        r, k = np.nonzero(peak)
        order = np.argsort(-g[r, k], kind='stable')
        r, k = r[order], k[order]
        cx, cy = (x_edges[k] + x_edges[k + 1]) / 2, (y_edges[r] + y_edges[r + 1]) / 2
        w, h = size.loc[c, 'w'] * width, size.loc[c, 'h'] * height
        boxes = np.column_stack([np.clip(cx - w / 2, 0, width), np.clip(cy - h / 2, 0, height),
                                 np.clip(cx + w / 2, 0, width), np.clip(cy + h / 2, 0, height)])
        out.append((g[r, k].astype(float), boxes))
    return out


def peak_predictions(peaks, ids, settings, probability=None, classes=range(N_CLASSES)):
    rows = []
    for image_id in ids:
        for c in classes:
            threshold, k = settings[c]
            if k == 0:
                continue
            scores, boxes = peaks[image_id][c]
            if probability is not None:
                scores = scores * probability[image_id][c]
            keep = np.flatnonzero(scores >= threshold)[:k]
            rows += [(image_id, c, *boxes[j], scores[j]) for j in keep]
    return pd.DataFrame(rows, columns=['image_id', 'class_id', *COORDS, 'confidence'])


def prefix_matches(scores, boxes, gt, iou_threshold=.4):
    """Greedy one-to-one matching of an image's peaks in descending-score order (same rule as match_detections).

    Any (min score, max boxes) setting keeps a prefix of this order, and greedy matching never revisits earlier
    decisions, so the TP flag of each kept peak is the same as here. That lets selection score every setting
    without re-matching.
    """
    tp = np.zeros(len(scores))
    if gt is None or not len(scores):
        return tp
    matched = np.zeros(len(gt), dtype=bool)
    for r in range(len(scores)):
        overlaps = iou(boxes[r], gt)
        overlaps[matched] = -1
        j = int(np.argmax(overlaps))
        if overlaps[j] >= iou_threshold:
            tp[r] = 1
            matched[j] = True
    return tp


def select_peak_settings(peaks, grids, ids, truth, probability=None, slow_check=False):
    settings, table = {}, []
    k_max = max(MAX_BOXES)
    gt_by = {key: part[COORDS].to_numpy(float) for key, part in truth[truth.image_id.isin(ids)].groupby(['image_id', 'class_id'])}
    for c in range(N_CLASSES):
        values = np.concatenate([grids[i][c].ravel() * (1 if probability is None else probability[i][c]) for i in ids])
        total_gt = sum(len(v) for (i, cc), v in gt_by.items() if cc == c)
        # Per image: top-k_max peak scores (scaled by the image probability if needed) and their prefix TP flags.
        score_list, tp_list, rank_list, order_list = [], [], [], []
        for n, i in enumerate(ids):
            scores, boxes = peaks[i][c]
            scores, boxes = scores[:k_max], boxes[:k_max]
            if probability is not None:
                scores = scores * probability[i][c]
            score_list.append(scores)
            tp_list.append(prefix_matches(scores, boxes, gt_by.get((i, c))))
            rank_list.append(np.arange(len(scores)))
            order_list.append(np.full(len(scores), n))
        all_scores, all_tp = np.concatenate(score_list), np.concatenate(tp_list)
        all_rank, all_image = np.concatenate(rank_list), np.concatenate(order_list)
        best = (-1., (np.inf, 0))
        for q in PEAK_QUANTILES:
            threshold = -np.inf if q is None else float(np.quantile(values, q))
            for k in MAX_BOXES:
                keep = (all_scores >= threshold) & (all_rank < k)   # scores are descending within an image: a prefix
                # Rank like match_detections: confidence descending, ties in (image, peak) order (stable sort).
                order = np.lexsort((all_rank[keep], all_image[keep], -all_scores[keep]))
                ap = ap_from_flags(all_tp[keep][order], total_gt=total_gt) if total_gt else None
                if slow_check:
                    predictions = peak_predictions(peaks, ids, {c: (threshold, k)}, probability, classes=[c])
                    m = match_detections(predictions, truth[truth.image_id.isin(ids)], .4, classes=[c])[c]
                    slow = ap_from_flags(m['tp'], total_gt=sum(m['gt_per_image'].values()))
                    assert (slow is None and ap is None) or abs(slow - ap) < 1e-12, (c, q, k, slow, ap)
                table.append(dict(class_id=c, peak_quantile=q, threshold=threshold, max_boxes=k, selection_ap=ap,
                                  predicted_boxes=int(keep.sum())))
                if ap is not None and ap > best[0]:
                    best = (ap, (threshold, k))
        settings[c] = best[1]
    return settings, pd.DataFrame(table)


def point_map(predictions, truth, ids, threshold):
    matches = match_detections(predictions, truth[truth.image_id.isin(ids)], threshold)
    aps = [ap_from_flags(m['tp'], total_gt=sum(m['gt_per_image'].values())) for m in matches.values()]
    return float(np.mean([a for a in aps if a is not None]))


def macro_samples(predictions, truth, ids, threshold, n_boot):
    matches = match_detections(predictions, truth[truth.image_id.isin(ids)], threshold)
    return np.nanmean(bootstrap_detection_ap(matches, ids, n_boot=n_boot, seed=SEED), axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--manifest', default='data/processed/png_manifest.csv')
    parser.add_argument('--grids', nargs='+', default=['level1=data/cache/grids_level1.npz', 'level2=data/cache/grids_level2.npz'])
    parser.add_argument('--phase4', default=str(ROOT / 'results/phase4'))
    parser.add_argument('--image-probs', nargs='+', default=[
        'level1=results/phase1/oof_baseline.npz,results/baseline/tuning_predictions.npz',
        'level2=results/phase1/oof_transfer.npz,results/transfer/tuning_predictions.npz'])
    parser.add_argument('--prior', default=str(ROOT / 'results/phase4/prior'))
    parser.add_argument('--output', default='results/phase5/mitigation')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    parser.add_argument('--slow-check', action='store_true', help='tests: verify fast selection against full re-matching')
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frame = load_partitions(args.partitions)
    report = dict(split_check='skipped (synthetic test)' if args.skip_split_check else verify_split(frame), method=__doc__)
    roles = selection_roles(frame, 'holdout')
    boxes = pd.read_csv(args.boxes)
    sizes, size_support = typical_sizes(boxes, roles)
    sizes.assign(fit_boxes=size_support).to_csv(out / 'typical_box_sizes.csv')
    manifest = pd.read_csv(args.manifest).set_index('image_id')
    excluded = [] if args.skip_split_check else near_duplicate_exclusions('tune')
    probs = {k: v.split(',') for k, v in (item.split('=', 1) for item in args.image_probs)}
    prior_files = {v: Path(args.prior) / f'tune_predictions_{v}.csv' for v in ['prior_x_baseline_prob', 'prior_x_transfer_prob']}
    prior_ref = {'level1': 'prior_x_baseline_prob', 'level2': 'prior_x_transfer_prob'}

    results, per_class, selection, paired = {}, [], [], {}
    for item in args.grids:
        level, path = item.split('=', 1)
        grids, edges, grid_roles = load_grids(path)
        select = [i for i in grids if grid_roles[i] == 'select']
        tune = [i for i in grids if grid_roles[i] == 'tune']
        if set(select) != set(roles.index[roles.eq('select')]) or len(tune) != frame.split.eq('tune').sum():
            raise ValueError(f'{path}: selection/tune images do not match the holdout roles')
        probability = require_image_probabilities(probs[level], select + tune)
        phase4 = json.loads((Path(args.phase4) / level / 'summary.json').read_text(encoding='utf-8'))
        peaks = {i: image_peaks(grids[i], *edges[i], sizes, *manifest.loc[i, ['png_width', 'png_height']]) for i in grids}
        for variant, prob in [('heatmap', None), ('heatmap_x_image_prob', probability)]:
            key = f'{level}/{variant}'
            # Before: the Phase 4 decoder on the same heatmaps with the Phase 4 thresholds.
            thresholds = np.array([np.inf if t is None else t for t in phase4['results'][variant]['thresholds']])
            source = grids if prob is None else {i: g * prob[i][:, None, None] for i, g in grids.items()}
            before = decode_all(source, edges, thresholds, tune)
            t0 = time.perf_counter()
            settings, table = select_peak_settings(peaks, grids, select, boxes, prob, slow_check=args.slow_check)
            after = peak_predictions(peaks, tune, settings, prob)
            after.to_csv(out / f'tune_predictions_{level}_peak_{variant}.csv', index=False)
            selection.append(table.assign(level=level, variant=variant,
                                          chosen=[settings[c] == (t, k) for c, t, k in zip(table.class_id, table.threshold, table.max_boxes)]))
            results[key] = {}
            for decoder, predictions in [('components (Phase 4)', before), ('peak (mitigation)', after)]:
                tab, summary = evaluate(predictions, boxes, tune, n_boot=args.n_boot, label=f'{key}/{decoder}')
                summary['near_duplicate_sensitivity'] = near_duplicate_map(predictions, boxes, tune, excluded)
                summary['tune_predicted_boxes'] = int(len(predictions))
                results[key][decoder] = summary
                per_class.append(tab.assign(level=level, variant=variant, decoder=decoder))
            results[key]['phase4_reproduced'] = all(
                abs(results[key]['components (Phase 4)'][i]['mAP'] - phase4['results'][variant][i]['mAP']) < 1e-9 for i in ['iou_0.4', 'iou_0.5'])
            results[key]['peak_settings'] = {CLASS_NAMES[c]: dict(min_peak_score=None if not np.isfinite(t) else float(t), max_boxes=int(k))
                                             for c, (t, k) in settings.items()}
            results[key]['selection_seconds'] = time.perf_counter() - t0
            # Paired bootstrap: after - before, and each decoder - location prior (same image resamples).
            prior = pd.read_csv(prior_files[prior_ref[level]]) if prior_files[prior_ref[level]].exists() else None
            for threshold in [.4, .5]:
                methods = {'before': before, 'after': after}
                if prior is not None:
                    methods['prior'] = prior
                point = {k: point_map(p, boxes, tune, threshold) for k, p in methods.items()}
                samples = {k: macro_samples(p, boxes, tune, threshold, args.n_boot) for k, p in methods.items()}
                pairs = [('after_minus_before', 'after', 'before')]
                if prior is not None:
                    pairs += [('before_minus_prior', 'before', 'prior'), ('after_minus_prior', 'after', 'prior')]
                paired[f'{key}/iou_{threshold}'] = {
                    name: dict(difference=point[x] - point[y],
                               ci=[float(np.nanquantile(samples[x] - samples[y], .025)), float(np.nanquantile(samples[x] - samples[y], .975))],
                               share_le_zero=float(np.nanmean((samples[x] - samples[y]) <= 0))) for name, x, y in pairs}
            print(json.dumps({key: {d: results[key][d]['iou_0.4']['mAP'] for d in ['components (Phase 4)', 'peak (mitigation)']}}), flush=True)

    pd.concat(per_class).to_csv(out / 'per_class.csv', index=False)
    pd.concat(selection).to_csv(out / 'peak_selection.csv', index=False)
    report.update(results=results, paired=paired, prior_reference=prior_ref, wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'summary.json', report)
    print(json.dumps(paired, indent=2))


if __name__ == '__main__':
    main()
