"""Phase 4 reference: location-prior "localizer" (no image content used for the box itself).

For each class, one fixed box at the mean location of that class's majority consensus boxes in the train split,
in image-relative coordinates (x / width, y / height), scaled to each tune image's size. Its confidence is the
image-level probability of the class from a classifier (baseline -> compare with Level 1, transfer -> Level 2).
No tuning, so nothing is selected on tune. Evaluated with the same metrics as the localizers
(localization_common.evaluate: AP@0.4/0.5, mAP with 95% bootstrap CIs; near-duplicate sensitivity).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import N_CLASSES, ROOT, load_partitions, near_duplicate_exclusions, verify_split, write_json
from localization_common import COORDS, evaluate, near_duplicate_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--manifest', default='data/processed/png_manifest.csv')
    parser.add_argument('--image-probs', nargs='+', default=[
        'baseline=' + str(ROOT / 'results/baseline/tuning_predictions.npz'),
        'transfer=' + str(ROOT / 'results/transfer/tuning_predictions.npz')])
    parser.add_argument('--output', default='results/phase4/prior')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frame = load_partitions(args.partitions)
    report = dict(split_check='skipped (synthetic test)' if args.skip_split_check else verify_split(frame))
    boxes = pd.read_csv(args.boxes)
    train = boxes[boxes.split.eq('train')]
    rel = pd.DataFrame({'class_id': train.class_id, 'x0': train.x_min / train.width, 'y0': train.y_min / train.height,
                        'x1': train.x_max / train.width, 'y1': train.y_max / train.height})
    prior = rel.groupby('class_id')[['x0', 'y0', 'x1', 'y1']].mean().reindex(range(N_CLASSES))
    prior.assign(train_boxes=rel.class_id.value_counts().reindex(range(N_CLASSES), fill_value=0)).to_csv(out / 'prior_boxes.csv')
    tune_ids = frame.image_id[frame.split.eq('tune')].tolist()
    sizes = pd.read_csv(args.manifest).set_index('image_id').loc[tune_ids, ['png_width', 'png_height']]
    excluded = near_duplicate_exclusions('tune') if not args.skip_split_check else []

    per_class, results = [], {}
    for item in args.image_probs:
        name, path = item.split('=', 1)
        saved = np.load(path)
        probability = dict(zip(saved['image_ids'].astype(str), saved['p'].astype(float)))
        rows = []
        for image_id in tune_ids:
            w, h = sizes.loc[image_id]
            for c in range(N_CLASSES):
                if prior.loc[c].isna().any():
                    continue                                      # no training boxes for this class
                x0, y0, x1, y1 = prior.loc[c]
                rows.append((image_id, c, x0 * w, y0 * h, x1 * w, y1 * h, probability[image_id][c]))
        predictions = pd.DataFrame(rows, columns=['image_id', 'class_id', *COORDS, 'confidence'])
        variant = f'prior_x_{name}_prob'
        predictions.to_csv(out / f'tune_predictions_{variant}.csv', index=False)
        table, summary = evaluate(predictions, boxes, tune_ids, n_boot=args.n_boot, label=variant)
        summary['near_duplicate_sensitivity'] = near_duplicate_map(predictions, boxes, tune_ids, excluded)
        summary['tune_predicted_boxes'] = int(len(predictions))
        per_class.append(table)
        results[variant] = summary
    pd.concat(per_class).to_csv(out / 'per_class.csv', index=False)
    report.update(results=results, leaky_selection=False, method=__doc__, wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'summary.json', report)
    print(json.dumps({k: {i: v[i]['mAP'] for i in ['iou_0.4', 'iou_0.5']} for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()
