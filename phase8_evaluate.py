"""Phase 8: evaluate the LOCKED models by re-predicting from the locked files.

--split tune (default)   dry run: no unlock; must reproduce results/locked/locked_tune_summary.json
--split evaluation       the single final evaluation; needs results/EVAL_UNLOCKED; refuses to run twice

Every prediction is recomputed from images and the locked model files (hash-checked against
results/locked/manifest.json first); no saved prediction is reused. Rows:
  locked:      classifier_l1, classifier_l2, localizer_l1, localizer_l2
  reference:   reference_frozen_mnv3s, reference_prior_x_l1, reference_prior_x_l2
  sensitivity: sensitivity_level2_heatmap_only
Storage details of the original runs are replicated so tune reproduces exactly: Level 2 feature maps and Level 1
patch features were stored as float16 before scoring, so they are rounded the same way here.
Metrics: as lock_models.py (bootstrap CIs, 1,000 image resamples, seed 7057; paired differences; Platt-calibrated
Brier/ECE; F1 at the locked thresholds; mAP@0.4/0.5) plus the near-duplicate sensitivity.
"""
import argparse
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import (CLASS_NAMES, EVAL_LOCK_FILE, LABEL_COLUMNS, N_CLASSES, ROOT, SEED, bootstrap_indices, load_partitions,
                    near_duplicate_exclusions, paired_bootstrap_difference, write_json)
from localization_common import COORDS, decode_all, evaluate, near_duplicate_map
from lock_models import apply_platt, classifier_summary

LOCKED = ROOT / 'results/locked'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_manifest():
    manifest = json.loads((LOCKED / 'manifest.json').read_text(encoding='utf-8'))
    bad = [f for f, v in manifest['model_files'].items() if sha256(ROOT / f) != v]
    bad += [f for f, v in manifest['lock_files'].items() if sha256(LOCKED / f) != v]
    if bad:
        raise SystemExit(f'Locked files changed since locking: {bad}')
    return dict(entries_checked=len(manifest['model_files']) + len(manifest['lock_files']), mismatches=0,
                locked_on=manifest['locked_on'])


def locked(name):
    return json.loads((LOCKED / f'{name}.json').read_text(encoding='utf-8'))


# ---------------------------------------------------------------- classifiers

def predict_l1(ids, images):
    import joblib
    from train_baseline import features, predict
    bundle = joblib.load(ROOT / 'results/baseline/classical_baseline.joblib')   # project's own (hash-checked) file
    x = np.stack([features(Path(images) / f'{i}.png', 'hog_intensity') for i in ids])
    return predict(bundle['models'], x)


def predict_frozen(ids, images):
    from torchvision.models import mobilenet_v3_small
    from train_transfer import encode_images
    bundle = torch.load(ROOT / 'results/transfer/transfer_model.pt', map_location='cpu', weights_only=True)
    net = mobilenet_v3_small(weights=None)
    encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    encoder.load_state_dict(bundle['encoder'])
    encoder.eval()
    x = encode_images(ids, images, encoder)
    head = nn.Linear(576, N_CLASSES)
    head.load_state_dict(bundle['head'])
    head.eval()
    with torch.inference_mode():
        return torch.sigmoid(head(torch.from_numpy((x - bundle['feature_mean'].numpy()) / bundle['feature_std'].numpy()))).numpy()


def predict_l2(ids, images):
    from torch.utils.data import DataLoader
    from phase3_finetune import EVAL_TF, Images, Model, predict
    saved = torch.load(ROOT / 'results/phase3/mnv3s_224_ft3.pt', map_location='cpu', weights_only=True)
    model = Model(saved['unfreeze'])
    model.load_state_dict(saved['state'])
    model.eval()
    loader = DataLoader(Images(images, ids, np.zeros((len(ids), N_CLASSES)), EVAL_TF), batch_size=64, num_workers=0)
    return predict(model, loader)


# ---------------------------------------------------------------- localizers

def level2_grids(ids, png):
    from localize_featuremap import CHANNELS, GRID, build_encoder, cell_geometry, load_tensor
    encoder, _ = build_encoder(ROOT / 'results/transfer/transfer_model.pt')
    saved = torch.load(ROOT / 'results/phase4/level2/featuremap_head.pt', map_location='cpu', weights_only=True)
    head = nn.Conv2d(CHANNELS, N_CLASSES, kernel_size=1)
    head.load_state_dict(saved['head'])
    head.eval()
    mean, std = saved['feature_mean'].numpy(), saved['feature_std'].numpy()
    lookup = {p.stem: p for p in Path(png).rglob('*.png')}
    grids, edges = {}, {}
    with torch.inference_mode():
        for s in range(0, len(ids), 16):                      # batch 16, as when the cache was built
            chunk = ids[s:s + 16]
            loaded = [load_tensor(lookup[i]) for i in chunk]
            maps = encoder(torch.stack([t for t, _ in loaded])).numpy().astype(np.float16)   # cache was float16
            for i, (_, size), m in zip(chunk, loaded, maps):
                cells = np.asarray(m, dtype=np.float32).reshape(CHANNELS, GRID * GRID).T
                logits = head(torch.from_numpy((cells - mean) / std)[:, :, None, None])[:, :, 0, 0]
                grids[i] = torch.sigmoid(logits).numpy().T.reshape(N_CLASSES, GRID, GRID)
                edges[i] = cell_geometry(*size)[1]
    return grids, edges


def _patch_job(path):
    from PIL import Image
    from localize_patches import patch_features
    with Image.open(path) as opened:
        image = np.asarray(opened.convert('L'), dtype=np.float32) / 255
    features, _, shape, edges = patch_features(image)
    return features.astype(np.float16), shape, edges          # Phase 4 kept scoring features as float16


def level1_grids(ids, png, jobs):
    import joblib
    from joblib import Parallel, delayed
    from localize_patches import patches_to_cells, score
    bundle = joblib.load(ROOT / 'results/phase4/level1/patch_model.joblib')   # project's own (hash-checked) file
    lookup = {p.stem: p for p in Path(png).rglob('*.png')}
    results = Parallel(n_jobs=jobs, batch_size=16)(delayed(_patch_job)(str(lookup[i])) for i in ids)
    grids, edges = {}, {}
    for i, (f16, shape, edge) in zip(ids, results):
        p = score(bundle['models'], bundle['scaler'].transform(f16.astype(np.float32)))
        grids[i], edges[i] = patches_to_cells(p, shape), edge
    return grids, edges


def peak_boxes(grids, edges, ids, probability, sizes_png):
    from phase5_decoder_mitigation import image_peaks, peak_predictions
    cfg = locked('localizer_l1')
    typical = pd.DataFrame(cfg['typical_box_sizes']).set_index('class_id')[['w', 'h']].reindex(range(N_CLASSES))
    settings = {c: (-np.inf if cfg['peak_settings'][CLASS_NAMES[c]]['min_peak_score'] is None
                    else cfg['peak_settings'][CLASS_NAMES[c]]['min_peak_score'], cfg['peak_settings'][CLASS_NAMES[c]]['max_boxes'])
                for c in range(N_CLASSES)}
    peaks = {i: image_peaks(grids[i], *edges[i], typical, *sizes_png.loc[i, ['png_width', 'png_height']]) for i in ids}
    return peak_predictions(peaks, ids, settings, probability)


def prior_boxes(ids, probability, sizes_png):
    prior = pd.DataFrame(locked('reference_prior_x_l1')['prior_boxes']).set_index('class_id')
    rows = []
    for i in ids:
        w, h = sizes_png.loc[i, ['png_width', 'png_height']]
        for c in range(N_CLASSES):
            if not prior.loc[c, ['x0', 'y0', 'x1', 'y1']].isna().any():
                x0, y0, x1, y1 = prior.loc[c, ['x0', 'y0', 'x1', 'y1']]
                rows.append((i, c, x0 * w, y0 * h, x1 * w, y1 * h, probability[i][c]))
    return pd.DataFrame(rows, columns=['image_id', 'class_id', *COORDS, 'confidence'])


def thresholds_of(name):
    return np.array([np.inf if t is None else t for t in (locked(name)['thresholds'][CLASS_NAMES[c]] for c in range(N_CLASSES))])


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['tune', 'evaluation'], default='tune')
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--manifest-png', default='data/processed/png_manifest.csv')
    parser.add_argument('--boxes', default=None, help='consensus boxes covering the split (default: by split)')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--n-boot', type=int, default=1000)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(8)
    evaluation = args.split == 'evaluation'
    out = ROOT / 'results/final_eval' / ('evaluation' if evaluation else 'dryrun_tune')
    if evaluation and (out / 'summary.json').exists():
        raise SystemExit(f'{out / "summary.json"} exists: the evaluation split is evaluated once only.')
    out.mkdir(parents=True, exist_ok=True)
    record = dict(split=args.split, started=datetime.datetime.now().isoformat(timespec='seconds'),
                  git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
                  manifest_check=verify_manifest(), eval_unlock_file_present=EVAL_LOCK_FILE.exists())
    frame = load_partitions(args.partitions, allow_evaluation=evaluation)
    ids = frame.image_id[frame.split.eq(args.split)].tolist()
    y = frame.set_index('image_id').loc[ids, LABEL_COLUMNS].to_numpy()
    boxes_path = args.boxes or ('data/processed/boxes_with_evaluation/majority_boxes.csv' if evaluation
                                else 'data/processed/boxes/majority_boxes.csv')
    boxes = pd.read_csv(boxes_path)
    boxes = boxes[boxes.image_id.isin(ids)]
    sizes_png = pd.read_csv(args.manifest_png).set_index('image_id')
    record.update(images=len(ids), boxes_file=boxes_path, ground_truth_boxes=int(len(boxes)))
    timings = {}

    # Classifiers (raw probabilities from the locked files).
    probs = {}
    for name, fn in [('classifier_l1', predict_l1), ('reference_frozen_mnv3s', predict_frozen), ('classifier_l2', predict_l2)]:
        t0 = time.perf_counter()
        probs[name] = fn(ids, args.images).astype(np.float32).astype(float)   # stored predictions were float32
        timings[f'{name}_seconds'] = time.perf_counter() - t0
        print(f'{name}: predicted {len(ids)} images in {timings[f"{name}_seconds"]:.0f}s', flush=True)
    indices = bootstrap_indices(len(ids), args.n_boot, SEED)
    excluded = near_duplicate_exclusions(args.split)
    keep = ~np.isin(np.array(ids), excluded)
    classifiers, per_class = {}, []
    for name, p in probs.items():
        cfg = locked(name)
        platt = [dict(slope=q['slope'], intercept=q['intercept']) for q in cfg['platt']]
        thresholds = [cfg['f1_thresholds_on_platt_probabilities'][CLASS_NAMES[c]] for c in range(N_CLASSES)]
        classifiers[name] = classifier_summary(name, y, p, platt, thresholds, indices, keep)
        np.savez_compressed(out / f'predictions_{name}.npz', image_ids=np.array(ids), p=p, p_platt=apply_platt(platt, p), y=y)
        for c in range(N_CLASSES):
            per_class.append(dict(model=name, class_id=c, class_name=CLASS_NAMES[c], positives=int(y[:, c].sum()),
                                  low_support=bool(y[:, c].sum() < 20), average_precision=classifiers[name]['per_class_ap'][c]))
    paired = {f'{a} - {b}': paired_bootstrap_difference(y, probs[b], probs[a], indices)
              for a, b in [('classifier_l2', 'classifier_l1'), ('classifier_l2', 'reference_frozen_mnv3s'),
                           ('reference_frozen_mnv3s', 'classifier_l1')]}
    pd.DataFrame(per_class).to_csv(out / 'per_class_classifiers.csv', index=False)

    # Localizers.
    prob_l1 = dict(zip(ids, probs['classifier_l1']))
    prob_l2 = dict(zip(ids, probs['classifier_l2']))
    t0 = time.perf_counter()
    g2, e2 = level2_grids(ids, args.png)
    timings['level2_grids_seconds'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    g1, e1 = level1_grids(ids, args.png, args.jobs)
    timings['level1_grids_seconds'] = time.perf_counter() - t0
    predictions = {
        'localizer_l2': decode_all({i: g * prob_l2[i][:, None, None] for i, g in g2.items()}, e2, thresholds_of('localizer_l2'), ids),
        'sensitivity_level2_heatmap_only': decode_all(g2, e2, thresholds_of('sensitivity_level2_heatmap_only'), ids),
        'localizer_l1': peak_boxes(g1, e1, ids, prob_l1, sizes_png),
        'reference_prior_x_l1': prior_boxes(ids, prob_l1, sizes_png),
        'reference_prior_x_l2': prior_boxes(ids, prob_l2, sizes_png),
    }
    localizers, loc_class = [], []
    for name, pred in predictions.items():
        pred.to_csv(out / f'predictions_{name}.csv', index=False)
        table, s = evaluate(pred, boxes, ids, n_boot=args.n_boot, label=name)
        loc_class.append(table)
        nd = near_duplicate_map(pred, boxes, ids, excluded)
        localizers.append(dict(model=name, **{f'mAP_{i}': s[i]['mAP'] for i in ['iou_0.4', 'iou_0.5']},
                               **{f'mAP_{i}_ci': s[i]['mAP_ci'] for i in ['iou_0.4', 'iou_0.5']},
                               mAP_iou_0_4_excluding_low_box_support=s['iou_0.4']['mAP_excluding_low_box_support'],
                               mAP_iou_0_4_without_near_duplicates=nd['mAP_iou_0.4_without_near_duplicates'],
                               mAP_iou_0_5_without_near_duplicates=nd['mAP_iou_0.5_without_near_duplicates'],
                               near_duplicate_images_excluded=nd['excluded_images'], predicted_boxes=int(len(pred))))
        print(f'{name}: mAP@0.4 {s["iou_0.4"]["mAP"]:.4f}', flush=True)
    pd.concat(loc_class).to_csv(out / 'per_class_localizers.csv', index=False)

    record.update(near_duplicate_images_excluded=int((~keep).sum()), timings=timings,
                  finished=datetime.datetime.now().isoformat(timespec='seconds'), wall_clock_seconds=time.perf_counter() - started)
    summary = dict(record=record, classifiers=classifiers, paired_classifiers=paired, localizers=localizers)
    pd.DataFrame([{k: v for k, v in c.items() if k != 'per_class_ap'} for c in classifiers.values()]).to_csv(out / 'classifiers.csv', index=False)
    pd.DataFrame(localizers).to_csv(out / 'localizers.csv', index=False)

    if not evaluation:   # dry run: compare with the lock-time tune summary
        ref = json.loads((LOCKED / 'locked_tune_summary.json').read_text(encoding='utf-8'))
        comparison = []
        for name, c in classifiers.items():
            for metric in ['macro_ap', 'macro_auc', 'macro_f1_locked_thresholds', 'mean_brier_platt', 'mean_brier_raw', 'mean_ece_platt']:
                comparison.append(dict(row=name, metric=metric, dry_run=c[metric], locked=ref['classifiers'][name][metric],
                                       abs_difference=abs(c[metric] - ref['classifiers'][name][metric])))
        locked_loc = {r['model']: r for r in ref['localizers']}
        for r in localizers:
            for metric in ['mAP_iou_0.4', 'mAP_iou_0.5']:
                comparison.append(dict(row=r['model'], metric=metric, dry_run=r[metric], locked=locked_loc[r['model']][metric],
                                       abs_difference=abs(r[metric] - locked_loc[r['model']][metric])))
        comparison = pd.DataFrame(comparison)
        comparison.to_csv(out / 'dryrun_vs_locked.csv', index=False)
        cls = comparison[comparison.row.str.startswith(('classifier', 'reference_frozen'))]
        loc = comparison[~comparison.index.isin(cls.index)]
        summary['dry_run_check'] = dict(classifier_max_abs_difference=float(cls.abs_difference.max()),
                                        localizer_max_abs_difference=float(loc.abs_difference.max()),
                                        passed=bool(cls.abs_difference.max() <= 1e-6 and loc.abs_difference.max() == 0))
        print(comparison.to_string())
        print(json.dumps(summary['dry_run_check']))
    write_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
