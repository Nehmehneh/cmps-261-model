"""Phase 1: fair thresholds, calibration and bootstrap uncertainty for the two existing models.

Stages
  oof       5-fold stratified refits on the TRAIN split only (stratified on any_abnormality,
            seed 7057) -> results/phase1/oof_{baseline,transfer}.npz. Also refits each
            configuration on all of train and checks it reproduces the saved tune predictions,
            which shows the OOF pipeline is the same training procedure.
  evaluate  Thresholds (fixed 0.5 vs per-class F1-optimal on train OOF) and calibrators
            (Platt / isotonic fitted on train OOF) are applied unchanged to the saved models'
            tune predictions. Nothing is scored on the rows it was fitted on.
            --allow-partial computes what the available inputs support and records the rest
            as skipped (never filled in).

The evaluation split is never loaded (common.load_partitions drops it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CLASS_NAMES, LABEL_COLUMNS, N_CLASSES, ROOT, SEED, bootstrap_indices, bootstrap_summary,
                    expected_calibration_error, load_partitions, paired_bootstrap_difference,
                    per_class_ap_auc, reliability_curve, timer, verify_split, write_json,
                    NEAR_DUPLICATE_THRESHOLD, near_duplicate_exclusions)

MODELS = ['baseline', 'transfer']
CALIBRATIONS = ['raw', 'platt', 'isotonic']
LOW_SUPPORT = 20
EPS = 1e-6


# ======================================================================= OOF stage

def fit_predict_baseline(x_tr, y_tr, x_te):
    from train_baseline import fit_models, predict
    return predict(fit_models(x_tr, y_tr, .001), x_te)


def fit_predict_transfer(x_tr, y_tr, x_te, epochs=25, weight_decay=.1):
    """Same recipe as train_transfer.py for the selected configuration (wd 0.1, epoch 25)."""
    import torch
    from torch import nn
    mean = x_tr.mean(0)
    std = x_tr.std(0).clip(.01)
    xt = torch.from_numpy((x_tr - mean) / std)
    xv = torch.from_numpy((x_te - mean) / std)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    pos = yt.sum(0)
    pos_weight = ((len(yt) - pos) / pos.clamp(min=1)).sqrt().clamp(max=20)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    torch.manual_seed(SEED)
    head = nn.Linear(x_tr.shape[1], N_CLASSES)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=weight_decay)
    for _ in range(epochs):
        head.train()
        for indices in torch.randperm(len(xt)).split(128):
            optimizer.zero_grad()
            loss_function(head(xt[indices]), yt[indices]).backward()
            optimizer.step()
    head.eval()
    with torch.inference_mode():
        return torch.sigmoid(head(xv)).numpy()


def load_cache(path, frame):
    saved = np.load(path)
    if not np.array_equal(saved['ids'].astype(str), frame.image_id.to_numpy(dtype=str)):
        raise ValueError(f'{path} does not match the fixed train+tune partitions')
    return saved['x']


def run_oof(args):
    import torch
    from sklearn.model_selection import StratifiedKFold
    torch.set_num_threads(4)
    np.random.seed(SEED)
    out = Path(args.output)
    frame = load_partitions(args.partitions)
    split_check = verify_split(frame) if not args.skip_split_check else 'skipped (--skip-split-check, synthetic tests only)'
    train = frame.split.eq('train').to_numpy()
    tune = frame.split.eq('tune').to_numpy()
    y = frame[LABEL_COLUMNS].to_numpy()
    caches = dict(baseline=Path(args.hog_cache), transfer=Path(args.frozen_cache))
    missing = [str(p) for p in caches.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f'Feature caches missing (run reproduction_check.py first): {missing}')
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(
        np.zeros(train.sum()), frame.loc[train, 'any_abnormality']))
    fold_id = np.full(train.sum(), -1)
    for k, (_, held) in enumerate(folds):
        fold_id[held] = k
    report = dict(split_check=split_check)
    for name, fit in [('baseline', fit_predict_baseline), ('transfer', fit_predict_transfer)]:
        x = load_cache(caches[name], frame)
        xtr, ytr = x[train], y[train]
        timings = {}
        oof = np.full(ytr.shape, np.nan)
        for k, (fit_rows, held) in enumerate(folds):
            with timer(timings, f'fold_{k}_seconds'):
                oof[held] = fit(xtr[fit_rows], ytr[fit_rows], xtr[held])
            print(f'{name} fold {k + 1}/5 done in {timings[f"fold_{k}_seconds"]:.1f}s', flush=True)
        assert np.isfinite(oof).all()
        # Faithfulness check: the same procedure on all of train must reproduce the saved model.
        with timer(timings, 'full_refit_seconds'):
            refit = fit(xtr, ytr, x[tune])
        stored = np.load(ROOT / f'results/{name}/tuning_predictions.npz')
        assert np.array_equal(stored['image_ids'], frame.loc[tune, 'image_id'].to_numpy(dtype=str))
        np.savez_compressed(out / f'oof_{name}.npz', image_ids=frame.loc[train, 'image_id'].to_numpy(dtype=str),
                            y=ytr, p=oof, fold=fold_id)
        report[name] = dict(timings=timings, full_refit_vs_saved_tune_max_abs_diff=float(np.abs(refit - stored['p']).max()),
                            fold_sizes=[int(len(h)) for _, h in folds])
    return report


# ======================================================================= calibration / thresholds

def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_calibrators(p_oof, y_oof):
    """Per-class Platt (unpenalised logistic regression on the logit) and isotonic (clip) calibrators."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    platt, iso = [], []
    for c in range(p_oof.shape[1]):
        platt.append(LogisticRegression(C=np.inf, max_iter=1000).fit(_logit(p_oof[:, c])[:, None], y_oof[:, c]))
        iso.append(IsotonicRegression(y_min=0., y_max=1., out_of_bounds='clip').fit(p_oof[:, c], y_oof[:, c]))
    return dict(platt=platt, isotonic=iso)


def apply_calibration(kind, calibrators, p):
    if kind == 'raw':
        return p
    if kind == 'platt':
        return np.column_stack([m.predict_proba(_logit(p[:, c])[:, None])[:, 1] for c, m in enumerate(calibrators['platt'])])
    return np.column_stack([m.predict(p[:, c]) for c, m in enumerate(calibrators['isotonic'])])


def f1_thresholds(y, p):
    """Per-class threshold maximising F1 over all distinct scores (exact, not a grid)."""
    from sklearn.metrics import precision_recall_curve
    out = []
    for c in range(y.shape[1]):
        precision, recall, thresholds = precision_recall_curve(y[:, c], p[:, c])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        out.append(float(thresholds[int(np.argmax(f1))]))
    return np.array(out)


def threshold_metrics(y, p, thresholds):
    predicted = p >= thresholds[None, :]
    tp = (predicted & (y == 1)).sum(0)
    fp = (predicted & (y == 0)).sum(0)
    fn = (~predicted & (y == 1)).sum(0)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.)
    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.)
    return dict(precision=precision, recall=recall, f1=f1, predicted_positive=predicted.sum(0))


def brier_ece(y, p, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    brier = ((p - y) ** 2).mean(0)
    ece = np.array([expected_calibration_error(y[:, c], p[:, c]) for c in range(y.shape[1])])
    return brier, ece


# ======================================================================= evaluate stage

def fmt_ci(value, ci):
    return '' if value is None or ci[0] is None else f'{value:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]'


def run_evaluate(args):
    out = Path(args.output)
    status = dict(skipped=[], inputs={})
    tune = {m: np.load(ROOT / f'results/{m}/tuning_predictions.npz') for m in MODELS}
    ids = tune['baseline']['image_ids']
    y = tune['baseline']['y'].astype(int)
    assert np.array_equal(ids, tune['transfer']['image_ids']) and np.array_equal(y, tune['transfer']['y'])
    support = y.sum(0)
    low = support < LOW_SUPPORT
    low_ids = [c for c in range(N_CLASSES) if low[c]]

    partitions_path = Path(args.partitions)
    frame = load_partitions(partitions_path) if partitions_path.exists() else None
    status['inputs']['partitions'] = frame is not None
    if frame is not None:
        status['split_check'] = verify_split(frame) if not args.skip_split_check else 'skipped'
    agreement = prevalence = None
    if frame is not None:
        indexed = frame.set_index('image_id')
        assert set(indexed.loc[ids, 'split']) == {'tune'}
        assert np.array_equal(indexed.loc[ids, LABEL_COLUMNS].to_numpy(), y), 'stored tune labels differ from partitions'
        disagreement = indexed.loc[ids, 'disagreement'].to_numpy(dtype=bool)
        agreement = dict(agreement=~disagreement, disagreement=disagreement)
        prevalence = frame.loc[frame.split.eq('train'), LABEL_COLUMNS].to_numpy().mean(0)
    else:
        status['skipped'] += ['agreement/disagreement split (needs disagreement column from image_partitions.csv)',
                              'training-prevalence reference (needs train labels from image_partitions.csv)']

    oof = {}
    for m in MODELS:
        path = out / f'oof_{m}.npz'
        if path.exists():
            oof[m] = np.load(path)
            if frame is not None:
                train_ids = frame.loc[frame.split.eq('train'), 'image_id'].to_numpy(dtype=str)
                assert np.array_equal(oof[m]['image_ids'], train_ids), f'OOF rows for {m} are not the train split'
            assert not set(oof[m]['image_ids']) & set(ids), 'OOF rows overlap tune'
    status['inputs']['oof'] = sorted(oof)
    for m in MODELS:
        if m not in oof:
            status['skipped'].append(f'{m}: OOF thresholds and Platt/isotonic calibration (needs oof_{m}.npz)')
    if (frame is None or len(oof) < 2) and not args.allow_partial:
        print(json.dumps(status, indent=2))
        raise SystemExit('Inputs missing; rerun with --allow-partial to compute the tune-only parts.')

    indices = bootstrap_indices(len(y), args.n_boot, SEED)
    timings = {}
    probabilities, thresholds, boot = {}, {}, {}
    comparison, per_class, calib_check = [], [], []
    for m in MODELS:
        p_raw = tune[m]['p'].astype(float)
        variants = {'raw': p_raw}
        oof_variants = {}
        if m in oof:
            p_oof, y_oof = oof[m]['p'].astype(float), oof[m]['y'].astype(int)
            with timer(timings, f'{m}_calibration_fit_seconds'):
                calibrators = fit_calibrators(p_oof, y_oof)
            slopes = [float(c.coef_[0, 0]) for c in calibrators['platt']]
            status.setdefault('platt_slopes', {})[m] = slopes
            if min(slopes) <= 0:
                status.setdefault('warnings', []).append(f'{m}: non-positive Platt slope for classes '
                    f'{[c for c, v in enumerate(slopes) if v <= 0]} (ranking would flip)')
            for kind in CALIBRATIONS:
                variants[kind] = apply_calibration(kind, calibrators, p_raw)
                # Calibrated OOF is used only to place thresholds in the same probability space.
                oof_variants[kind] = apply_calibration(kind, calibrators, p_oof)
        for kind, p in variants.items():
            probabilities[(m, kind)] = p
            with timer(timings, f'{m}_{kind}_bootstrap_seconds'):
                summary = bootstrap_summary(y, p, indices)
            boot[(m, kind)] = summary
            brier, ece = brier_ece(y, p)
            group = {g: brier_ece(y, p, mask) for g, mask in (agreement or {}).items()}
            policies = {'fixed_0.5': np.full(N_CLASSES, .5)}
            if kind in oof_variants:
                policies['oof_f1'] = f1_thresholds(oof[m]['y'].astype(int), oof_variants[kind])
            if m == 'baseline' and kind == 'raw':
                # Progress-report policy: thresholds tuned ON tune. Kept only to show its optimism.
                policies['tune_fitted_leaky'] = tune[m]['thresholds'].astype(float)
            ap = np.array([r['average_precision'] for r in summary['per_class']])
            auc = np.array([r['roc_auc'] for r in summary['per_class']])
            if kind != 'raw':
                raw = boot[(m, 'raw')]
                calib_check.append(dict(model=m, calibration=kind,
                    delta_macro_ap=summary['macro_ap'] - raw['macro_ap'],
                    delta_macro_auc=summary['macro_auc'] - raw['macro_auc'],
                    max_abs_delta_class_ap=float(np.max(np.abs(ap - [r['average_precision'] for r in raw['per_class']]))),
                    max_abs_delta_class_auc=float(np.max(np.abs(auc - [r['roc_auc'] for r in raw['per_class']])))))
            for policy, t in policies.items():
                thresholds[(m, kind, policy)] = t
                tm = threshold_metrics(y, p, t)
                row = dict(model=m, calibration=kind, threshold_policy=policy,
                           macro_ap=summary['macro_ap'], macro_ap_ci_low=summary['macro_ap_ci'][0],
                           macro_ap_ci_high=summary['macro_ap_ci'][1],
                           macro_ap_ci=fmt_ci(summary['macro_ap'], summary['macro_ap_ci']),
                           macro_auc=summary['macro_auc'], macro_auc_ci_low=summary['macro_auc_ci'][0],
                           macro_auc_ci_high=summary['macro_auc_ci'][1],
                           macro_auc_ci=fmt_ci(summary['macro_auc'], summary['macro_auc_ci']),
                           macro_ap_excluding_low_support=float(np.mean(ap[~low])),
                           macro_precision=float(tm['precision'].mean()), macro_recall=float(tm['recall'].mean()),
                           macro_f1=float(tm['f1'].mean()), macro_f1_excluding_low_support=float(tm['f1'][~low].mean()),
                           mean_brier=float(brier.mean()), mean_ece=float(ece.mean()),
                           pooled_ece=expected_calibration_error(y, p))
                for g in ['agreement', 'disagreement']:
                    row[f'n_{g}'] = int(agreement[g].sum()) if agreement else None
                    row[f'brier_{g}'] = float(group[g][0].mean()) if agreement else None
                    row[f'ece_{g}'] = float(group[g][1].mean()) if agreement else None
                row['low_support_classes'] = ';'.join(map(str, low_ids))
                comparison.append(row)
                for c in range(N_CLASSES):
                    pc = summary['per_class'][c]
                    per_class.append(dict(model=m, calibration=kind, threshold_policy=policy, class_id=c,
                        class_name=CLASS_NAMES[c], tune_positives=int(support[c]), low_support=bool(low[c]),
                        train_prevalence=None if prevalence is None else float(prevalence[c]),
                        threshold=float(t[c]), predicted_positive=int(tm['predicted_positive'][c]),
                        precision=float(tm['precision'][c]), recall=float(tm['recall'][c]), f1=float(tm['f1'][c]),
                        average_precision=pc['average_precision'], ap_ci_low=pc['ap_ci_low'], ap_ci_high=pc['ap_ci_high'],
                        ap_resamples_undefined=pc['resamples_ap_undefined'], roc_auc=pc['roc_auc'],
                        brier=float(brier[c]), ece=float(ece[c]),
                        brier_agreement=float(group['agreement'][0][c]) if agreement else None,
                        brier_disagreement=float(group['disagreement'][0][c]) if agreement else None))

    if prevalence is not None:
        p = np.tile(prevalence, (len(y), 1))
        brier, ece = brier_ece(y, p)
        group = {g: brier_ece(y, p, mask) for g, mask in agreement.items()}
        ap, auc = per_class_ap_auc(y, p)
        comparison.append(dict(model='train_prevalence', calibration='none', threshold_policy='none',
            macro_ap=float(np.mean(ap)), macro_auc=float(np.mean(auc)), mean_brier=float(brier.mean()),
            mean_ece=float(ece.mean()), pooled_ece=expected_calibration_error(y, p),
            **{f'n_{g}': int(agreement[g].sum()) for g in agreement},
            **{f'brier_{g}': float(group[g][0].mean()) for g in agreement},
            **{f'ece_{g}': float(group[g][1].mean()) for g in agreement},
            low_support_classes=';'.join(map(str, low_ids))))
        for c in range(N_CLASSES):
            per_class.append(dict(model='train_prevalence', calibration='none', threshold_policy='none', class_id=c,
                class_name=CLASS_NAMES[c], tune_positives=int(support[c]), low_support=bool(low[c]),
                train_prevalence=float(prevalence[c]), average_precision=float(ap[c]), roc_auc=float(auc[c]),
                brier=float(brier[c]), ece=float(ece[c]), brier_agreement=float(group['agreement'][0][c]),
                brier_disagreement=float(group['disagreement'][0][c])))

    # Paired bootstrap: transfer - baseline, same resampled images, for every shared calibration.
    paired = {}
    for kind in CALIBRATIONS:
        if ('baseline', kind) in probabilities and ('transfer', kind) in probabilities:
            paired[kind] = paired_bootstrap_difference(y, probabilities[('baseline', kind)],
                                                       probabilities[('transfer', kind)], indices)

    # Near-duplicate sensitivity: drop tune images in a cross-split pair with pixel correlation >= 0.97.
    excluded = set(near_duplicate_exclusions('tune'))
    keep = ~np.isin(ids.astype(str), list(excluded))
    sensitivity = []
    for (m, kind, policy), t in thresholds.items():
        p = probabilities[(m, kind)]
        for subset, mask in [('all tune', np.ones(len(y), bool)), ('without near-duplicates', keep)]:
            ap, auc = per_class_ap_auc(y[mask], p[mask])
            brier, ece = brier_ece(y[mask], p[mask])
            sensitivity.append(dict(model=m, calibration=kind, threshold_policy=policy, subset=subset, n_images=int(mask.sum()),
                                    macro_ap=float(np.nanmean(ap)), macro_auc=float(np.nanmean(auc)),
                                    macro_f1=float(threshold_metrics(y[mask], p[mask], t)['f1'].mean()),
                                    mean_brier=float(brier.mean()), mean_ece=float(ece.mean())))
    sens = pd.DataFrame(sensitivity)
    full = sens[sens.subset == 'all tune'].reset_index(drop=True)
    reduced = sens[sens.subset != 'all tune'].reset_index(drop=True)
    for metric in ['macro_ap', 'macro_auc', 'macro_f1', 'mean_brier', 'mean_ece']:
        reduced[f'delta_{metric}'] = reduced[metric] - full[metric]
    pd.concat([full, reduced]).to_csv(out / 'near_duplicate_sensitivity.csv', index=False)
    status['near_duplicate_sensitivity'] = dict(
        excluded_tune_images=len(excluded), threshold=NEAR_DUPLICATE_THRESHOLD,
        max_abs_delta={k: float(reduced[f'delta_{k}'].abs().max()) for k in ['macro_ap', 'macro_auc', 'macro_f1', 'mean_brier', 'mean_ece']})

    pd.DataFrame(comparison).to_csv(out / 'comparison_fixed.csv', index=False)
    pd.DataFrame(per_class).to_csv(out / 'per_class_fixed.csv', index=False)
    write_json(out / 'bootstrap.json', dict(
        n_boot=args.n_boot, seed=SEED, resampling='images with replacement; one index matrix shared by all models (paired)',
        intervals={f'{m}/{k}': {key: v for key, v in s.items() if not key.startswith('_')} for (m, k), s in boot.items()},
        paired_transfer_minus_baseline=paired))
    write_json(out / 'thresholds.json', {f'{m}/{k}/{pol}': t for (m, k, pol), t in thresholds.items()})
    write_json(out / 'calibration_rank_check.json', calib_check)
    with timer(timings, 'figures_seconds'):
        figures = make_figures(y, probabilities, prevalence, support, out / 'figures')
    status.update(low_support_classes={CLASS_NAMES[c]: int(support[c]) for c in low_ids},
                  figures=figures, timings=timings)
    return status


# ======================================================================= figures

COLORS = {'raw': '#2a78d6', 'platt': '#eb6834', 'isotonic': '#1baf7a'}   # dataviz reference slots 1-3
MARKERS = {'raw': 'o', 'platt': 's', 'isotonic': '^'}
LABELS = {'raw': 'Raw', 'platt': 'Platt', 'isotonic': 'Isotonic'}


def make_figures(y, probabilities, prevalence, support, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    ranking = prevalence if prevalence is not None else support
    top = [int(c) for c in np.argsort(-ranking, kind='mergesort')[:4]]
    written = []
    for m in MODELS:
        kinds = [k for k in CALIBRATIONS if (m, k) in probabilities]
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), constrained_layout=True)
        panels = [(CLASS_NAMES[c], y[:, c], {k: probabilities[(m, k)][:, c] for k in kinds}, f'{int(support[c])} positives')
                  for c in top]
        panels.append(('All classes pooled', y.ravel(), {k: probabilities[(m, k)].ravel() for k in kinds},
                       f'{y.size:,} image-class pairs'))
        for ax, (title, target, preds, sub) in zip(axes, panels):
            limit = 0
            for k in kinds:
                mean_p, observed, _ = reliability_curve(target, preds[k], bins=15)
                limit = max(limit, mean_p.max(), observed.max())
                ax.plot(mean_p, observed, color=COLORS[k], marker=MARKERS[k], markersize=6, linewidth=2,
                        label=LABELS[k])
            limit = min(1., limit * 1.08)
            ax.plot([0, limit], [0, limit], color='#8a8984', linestyle='--', linewidth=1, label='Perfect calibration')
            ax.set(xlim=(0, limit), ylim=(0, limit), title=f'{title}\n({sub}, tune)',
                   xlabel='Mean predicted probability (bin)', ylabel='Observed positive rate (bin)')
            ax.set_aspect('equal')
            ax.grid(color='#e4e3df', linewidth=.6)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
        axes[0].legend(frameon=False, loc='upper left', fontsize=9)
        fig.suptitle(f'{m.capitalize()} model: reliability on the tune split (15 equal-frequency bins; '
                     f'calibrators fitted on train out-of-fold predictions)', fontsize=11)
        path = folder / f'reliability_{m}.png'
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.as_posix())
    return dict(files=written, classes_shown=[CLASS_NAMES[c] for c in top],
                class_ranking='training prevalence' if prevalence is not None else 'tune support (partitions missing)')


# ======================================================================= main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['oof', 'evaluate'])
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--output', default='results/phase1')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    parser.add_argument('--hog-cache', default=str(ROOT / 'results/baseline/hog_features.npz'))
    parser.add_argument('--frozen-cache', default=str(ROOT / 'results/transfer/frozen_features.npz'))
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    report = run_oof(args) if args.stage == 'oof' else run_evaluate(args)
    report['wall_clock_seconds'] = time.perf_counter() - start
    report['partial'] = bool(report.get('skipped'))
    write_json(Path(args.output) / f'{args.stage}_run.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
