"""Lock the final models (approved 13 Nov 2026) and confirm them on tune. Train / holdout / tune only.

Locked set (results/phase3/selection.md):
  classifier_l1  saved HOG+intensity LR (majority targets, 100% of train); Platt + F1 thresholds from 5-fold train OOF
  classifier_l2  fine-tuned MobileNetV3-Small 224 px (results/phase3/mnv3s_224_ft3.pt, trained on the fit 80%);
                 Platt + F1 thresholds fitted on its predictions for the 2,100 train-holdout images
  localizer_l1   Level 1 patch model + peak decoder x classifier_l1 probability (settings chosen in Phase 5 on the
                 holdout with exactly these probabilities: the baseline's OOF predictions)
  localizer_l2   Level 2 feature-map head + component decoder x classifier_l2 probability; thresholds re-selected here
                 on the holdout with classifier_l2's holdout probabilities
Reference / sensitivity rows (not selections): frozen MobileNetV3-Small classifier (Platt + thresholds from train OOF),
location prior x classifier_l1 / classifier_l2 probability, Level 2 heatmap only (Phase 4 thresholds).
Model files stay where they are and are recorded with SHA-256 hashes; parameters are written as JSON (no pickle).
Image probabilities used inside the localizers are the classifiers' raw (uncalibrated) outputs, as in Phases 4-5.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CLASS_NAMES, LABEL_COLUMNS, N_CLASSES, ROOT, SEED, bootstrap_indices, bootstrap_summary,
                    expected_calibration_error, load_partitions, near_duplicate_exclusions, paired_bootstrap_difference,
                    per_class_ap_auc, verify_split, write_json)
from localization_common import (COORDS, apply_image_probability, decode_all, evaluate, load_grids, near_duplicate_map,
                                 select_thresholds, selection_roles)
from phase1_evaluation import f1_thresholds, fit_calibrators, threshold_metrics

OUT = ROOT / 'results/locked'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def platt_params(p, y):
    models = fit_calibrators(p, y)['platt']
    return [dict(slope=float(m.coef_[0, 0]), intercept=float(m.intercept_[0])) for m in models]


def apply_platt(params, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return np.column_stack([1 / (1 + np.exp(-(q['slope'] * z[:, c] + q['intercept']))) for c, q in enumerate(params)])


def classifier_summary(name, y, p, platt, thresholds, indices, keep):
    s = bootstrap_summary(y, p, indices)
    cal = apply_platt(platt, p)
    tm = threshold_metrics(y, cal, np.array(thresholds))
    ap_kept, _ = per_class_ap_auc(y[keep], p[keep])
    return dict(model=name, macro_ap=s['macro_ap'], macro_ap_ci=s['macro_ap_ci'], macro_auc=s['macro_auc'],
                macro_auc_ci=s['macro_auc_ci'], macro_f1_locked_thresholds=float(tm['f1'].mean()),
                macro_precision=float(tm['precision'].mean()), macro_recall=float(tm['recall'].mean()),
                mean_brier_raw=float(((p - y) ** 2).mean()), mean_brier_platt=float(((cal - y) ** 2).mean()),
                mean_ece_raw=float(np.mean([expected_calibration_error(y[:, c], p[:, c]) for c in range(N_CLASSES)])),
                mean_ece_platt=float(np.mean([expected_calibration_error(y[:, c], cal[:, c]) for c in range(N_CLASSES)])),
                macro_ap_without_near_duplicates=float(np.nanmean(ap_kept)), per_class_ap=[r['average_precision'] for r in s['per_class']])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--manifest', default='data/processed/png_manifest.csv')
    parser.add_argument('--n-boot', type=int, default=1000)
    args = parser.parse_args()
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_partitions(args.partitions)
    split_check = verify_split(frame)
    labels = frame.set_index('image_id')
    tune_ids = frame.image_id[frame.split.eq('tune')].to_numpy(dtype=str)
    y_tune = labels.loc[tune_ids, LABEL_COLUMNS].to_numpy()
    indices = bootstrap_indices(len(tune_ids), args.n_boot, SEED)
    keep = ~np.isin(tune_ids, near_duplicate_exclusions('tune'))

    # ---------------------------------------------------------------- classifiers
    oof_b, oof_t = np.load(ROOT / 'results/phase1/oof_baseline.npz'), np.load(ROOT / 'results/phase1/oof_transfer.npz')
    ft = np.load(ROOT / 'results/phase3/predictions/mnv3s_224_ft3.npz')
    sel_ids = ft['ids_select'].astype(str)
    y_sel = labels.loc[sel_ids, LABEL_COLUMNS].to_numpy()
    assert np.array_equal(ft['ids_tune'].astype(str), tune_ids)
    tune_b = np.load(ROOT / 'results/baseline/tuning_predictions.npz')
    tune_t = np.load(ROOT / 'results/transfer/tuning_predictions.npz')
    assert np.array_equal(tune_b['image_ids'].astype(str), tune_ids) and np.array_equal(tune_t['image_ids'].astype(str), tune_ids)

    classifiers = {}
    for key, fit_p, fit_y, fit_source, p_tune, files, description in [
        ('classifier_l1', oof_b['p'], oof_b['y'], '5-fold train OOF (results/phase1/oof_baseline.npz)', tune_b['p'],
         ['results/baseline/classical_baseline.joblib'], 'HOG (16 px) + intensity, 128 px; per-class balanced LR, C=0.001; majority targets; 100% of train'),
        ('classifier_l2', ft['p_select'], y_sel, 'predictions for the 2,100 train-holdout images (results/phase3/predictions/mnv3s_224_ft3.npz)',
         ft['p_tune'], ['results/phase3/mnv3s_224_ft3.pt'],
         'MobileNetV3-Small 224 px, last 3 blocks fine-tuned, augmentation, majority targets, best epoch 13; fit 80% of train'),
        ('reference_frozen_mnv3s', oof_t['p'], oof_t['y'], '5-fold train OOF (results/phase1/oof_transfer.npz)', tune_t['p'],
         ['results/transfer/transfer_model.pt'], 'frozen MobileNetV3-Small 224 px + linear head (wd 0.1, 25 epochs); 100% of train; REFERENCE ROW, not a selection'),
    ]:
        platt = platt_params(fit_p.astype(float), fit_y.astype(int))
        thresholds = f1_thresholds(fit_y.astype(int), apply_platt(platt, fit_p.astype(float))).tolist()
        params = dict(description=description, calibration='per-class Platt scaling on the logit', calibration_fitted_on=fit_source,
                      platt=[dict(class_name=CLASS_NAMES[c], **q) for c, q in enumerate(platt)],
                      f1_thresholds_on_platt_probabilities=dict(zip([CLASS_NAMES[c] for c in range(N_CLASSES)], thresholds)),
                      model_files={f: sha256(ROOT / f) for f in files})
        write_json(OUT / f'{key}.json', params)
        p_tune = p_tune.astype(float)
        np.savez_compressed(OUT / f'tune_predictions_{key}.npz', image_ids=tune_ids, p=p_tune, p_platt=apply_platt(platt, p_tune), y=y_tune)
        classifiers[key] = dict(p=p_tune, platt=platt, thresholds=thresholds,
                                summary=classifier_summary(key, y_tune, p_tune, platt, thresholds, indices, keep))
    paired = {f'{a} - {b}': paired_bootstrap_difference(y_tune, classifiers[b]['p'], classifiers[a]['p'], indices)
              for a, b in [('classifier_l2', 'classifier_l1'), ('classifier_l2', 'reference_frozen_mnv3s'),
                           ('reference_frozen_mnv3s', 'classifier_l1')]}

    # High-error examples for the locked classifiers (same rule as analyze_results.py: 30 largest |p - y| per model).
    rows = []
    disagreement = labels.loc[tune_ids, 'disagreement'].to_numpy(dtype=bool)
    for key in ['classifier_l1', 'classifier_l2']:
        error = np.abs(classifiers[key]['p'] - y_tune)
        for flat in np.argsort(error.ravel())[-30:][::-1]:
            i, c = np.unravel_index(flat, error.shape)
            rows.append(dict(model=key, image_id=tune_ids[i], class_id=int(c), target=int(y_tune[i, c]),
                             probability=float(classifiers[key]['p'][i, c]), disagreement=bool(disagreement[i]),
                             kind='false positive tendency' if y_tune[i, c] == 0 else 'false negative tendency'))
    pd.DataFrame(rows).to_csv(OUT / 'high_error_examples_locked.csv', index=False)

    # ---------------------------------------------------------------- localizers
    boxes = pd.read_csv(args.boxes)
    roles = selection_roles(frame, 'holdout')
    select = roles.index[roles.eq('select')].tolist()
    assert set(select) == set(sel_ids)
    tune_list = tune_ids.tolist()
    sizes = pd.read_csv(args.manifest).set_index('image_id')
    prob_l1 = {**dict(zip(oof_b['image_ids'].astype(str), oof_b['p'].astype(float))), **dict(zip(tune_ids, classifiers['classifier_l1']['p']))}
    prob_l2 = {**dict(zip(sel_ids, ft['p_select'].astype(float))), **dict(zip(tune_ids, classifiers['classifier_l2']['p']))}
    excluded = near_duplicate_exclusions('tune')
    localizers, predictions = {}, {}

    # L2: component decoder x classifier_l2 probability; thresholds re-selected on the holdout.
    grids, edges, grid_roles = load_grids(ROOT / 'data/cache/grids_level2.npz')
    scaled = apply_image_probability({i: g for i, g in grids.items()}, prob_l2)
    t0 = time.perf_counter()
    thr_l2, table = select_thresholds(scaled, edges, boxes, select)
    table.to_csv(OUT / 'localizer_l2_threshold_selection.csv', index=False)
    predictions['localizer_l2'] = decode_all(scaled, edges, thr_l2, tune_list)
    localizers['localizer_l2'] = dict(
        description='Level 2 frozen MobileNetV3-Small feature map (512 px, 16x16) + 1x1-conv head (epoch 18); component decoder; heatmap x classifier_l2 raw probability',
        thresholds={CLASS_NAMES[c]: (None if not np.isfinite(t) else float(t)) for c, t in enumerate(thr_l2)},
        thresholds_selected_on='train holdout, with classifier_l2 holdout probabilities', selection_seconds=time.perf_counter() - t0,
        model_files={f: sha256(ROOT / f) for f in ['results/phase4/level2/featuremap_head.pt', 'results/transfer/transfer_model.pt']})
    # Sensitivity: Level 2 heatmap only, Phase 4 thresholds.
    p4 = json.loads((ROOT / 'results/phase4/level2/summary.json').read_text(encoding='utf-8'))
    thr_h = np.array([np.inf if t is None else t for t in p4['results']['heatmap']['thresholds']])
    predictions['sensitivity_level2_heatmap_only'] = decode_all(grids, edges, thr_h, tune_list)
    localizers['sensitivity_level2_heatmap_only'] = dict(description='Level 2 heatmap without image probability (Phase 4 thresholds); SENSITIVITY ROW',
                                                         thresholds={CLASS_NAMES[c]: (None if not np.isfinite(t) else float(t)) for c, t in enumerate(thr_h)})

    # L1: peak decoder x classifier_l1 probability; settings from Phase 5 (chosen on the holdout with these probabilities).
    mit = json.loads((ROOT / 'results/phase5/mitigation/summary.json').read_text(encoding='utf-8'))
    predictions['localizer_l1'] = pd.read_csv(ROOT / 'results/phase5/mitigation/tune_predictions_level1_peak_heatmap_x_image_prob.csv')
    localizers['localizer_l1'] = dict(
        description='Level 1 HOG+intensity patch LR (C=0.1); peak decoder (typical-size box per heatmap peak); heatmap x classifier_l1 raw probability',
        peak_settings=mit['results']['level1/heatmap_x_image_prob']['peak_settings'],
        typical_box_sizes=pd.read_csv(ROOT / 'results/phase5/mitigation/typical_box_sizes.csv').to_dict('records'),
        settings_selected_on='train holdout, with the baseline OOF probabilities (= classifier_l1)',
        model_files={f: sha256(ROOT / f) for f in ['results/phase4/level1/patch_model.joblib']})

    # Reference: location prior x classifier probability.
    prior = pd.read_csv(ROOT / 'results/phase4/prior/prior_boxes.csv').set_index('class_id')
    for key, prob in [('reference_prior_x_l1', prob_l1), ('reference_prior_x_l2', prob_l2)]:
        rows = []
        for i in tune_list:
            w, h = sizes.loc[i, ['png_width', 'png_height']]
            for c in range(N_CLASSES):
                if not prior.loc[c, ['x0', 'y0', 'x1', 'y1']].isna().any():
                    x0, y0, x1, y1 = prior.loc[c, ['x0', 'y0', 'x1', 'y1']]
                    rows.append((i, c, x0 * w, y0 * h, x1 * w, y1 * h, prob[i][c]))
        predictions[key] = pd.DataFrame(rows, columns=['image_id', 'class_id', *COORDS, 'confidence'])
        localizers[key] = dict(description=f'location prior (mean train box per class) x {key[-2:]} classifier raw probability; REFERENCE ROW')
    localizers['reference_prior_x_l1']['prior_boxes'] = prior.reset_index().to_dict('records')

    loc_rows, per_class = [], []
    for key, pred in predictions.items():
        pred.to_csv(OUT / f'tune_predictions_{key}.csv', index=False)
        table, s = evaluate(pred, boxes, tune_list, n_boot=args.n_boot, label=key)
        per_class.append(table)
        nd = near_duplicate_map(pred, boxes, tune_list, excluded)
        loc_rows.append(dict(model=key, **{f'mAP_{i}': s[i]['mAP'] for i in ['iou_0.4', 'iou_0.5']},
                             **{f'mAP_{i}_ci': s[i]['mAP_ci'] for i in ['iou_0.4', 'iou_0.5']},
                             mAP_iou_0_4_without_near_duplicates=nd['mAP_iou_0.4_without_near_duplicates'], predicted_boxes=int(len(pred))))
    pd.concat(per_class).to_csv(OUT / 'tune_localizer_per_class.csv', index=False)
    for key, params in localizers.items():
        write_json(OUT / f'{key}.json', params)

    # ---------------------------------------------------------------- manifest
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    summary = dict(classifiers={k: v['summary'] for k, v in classifiers.items()}, paired_classifiers=paired,
                   localizers=loc_rows, wall_clock_seconds=time.perf_counter() - started)
    write_json(OUT / 'locked_tune_summary.json', summary)
    pd.DataFrame([{k: v for k, v in c['summary'].items() if k != 'per_class_ap'} for c in classifiers.values()]).to_csv(OUT / 'locked_tune_classifiers.csv', index=False)
    pd.DataFrame(loc_rows).to_csv(OUT / 'locked_tune_localizers.csv', index=False)
    files = sorted(p for p in OUT.glob('*') if p.is_file() and p.name != 'manifest.json')    # every lock file, written above
    manifest = dict(
        locked_on=time.strftime('%Y-%m-%d %H:%M'), git_commit_before_lock=commit, split_check=split_check,
        decisions='results/phase3/selection.md (approved by the user on 13 Nov 2026)',
        locked=['classifier_l1', 'classifier_l2', 'localizer_l1', 'localizer_l2'],
        reference_and_sensitivity_rows=['reference_frozen_mnv3s', 'reference_prior_x_l1', 'reference_prior_x_l2',
                                        'sensitivity_level2_heatmap_only'],
        model_files={f: sha256(ROOT / f) for f in sorted({f for k in list(classifiers) + list(localizers)
                                                           for f in json.loads((OUT / f'{k}.json').read_text(encoding='utf-8')).get('model_files', {})})},
        lock_files={p.name: sha256(p) for p in files},
        evaluation_split_used=False)
    write_json(OUT / 'manifest.json', manifest)
    print(json.dumps(dict(classifiers={k: {m: v['summary'][m] for m in ['macro_ap', 'macro_ap_ci', 'macro_f1_locked_thresholds', 'mean_brier_platt']}
                                       for k, v in classifiers.items()},
                          paired={k: v['macro_ap'] for k, v in paired.items()}, localizers=loc_rows), indent=2, default=str))


if __name__ == '__main__':
    main()
