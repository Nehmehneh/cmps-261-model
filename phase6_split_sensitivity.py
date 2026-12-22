"""Phase 6: split sensitivity. The evaluation split stays fixed (and unloaded); train+tune is re-split.

Seeds: 7057 is the original split as saved (it cannot be regenerated without evaluation labels, see
common.resplit); seeds 1-4 draw new tune sets of the same size, stratified on any_abnormality.
Per split, the final configurations are refitted on the new train rows from cached features and
scored on the new tune rows:
  baseline   HOG + intensity logistic regression, C = 0.001 (results/baseline/hog_features.npz)
  transfer   frozen MobileNetV3-Small + linear head, weight decay 0.1, 25 epochs (frozen_features.npz)
  level2     feature-map localizer (cached maps), re-selected on each split's own train holdout
  level1     patch localizer, opt-in (--localizers level1 level2): no feature cache, ~20 min per split
Classification hyperparameters are NOT re-selected per split: they were chosen on the original tune
set, part of which is training data in the re-splits. The localizers re-select on each split.
Localizers run the heatmap variant only, because no out-of-fold image probabilities exist for re-splits.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABEL_COLUMNS, N_CLASSES, ROOT, SEED, load_partitions, per_class_ap_auc, resplit, verify_split, write_json
from phase1_evaluation import fit_predict_baseline, fit_predict_transfer

SEEDS = [7057, 1, 2, 3, 4]
SCRIPTS = {'level1': 'localize_patches.py', 'level2': 'localize_featuremap.py'}
LOWER_IS_BETTER = {'mean_brier'}


def load_cache(path, frame):
    saved = np.load(path)
    if not np.array_equal(saved['ids'].astype(str), frame.image_id.to_numpy(dtype=str)):
        raise ValueError(f'{path} does not match the fixed train+tune partitions')
    return saved['x']


def classification_metrics(y, p):
    ap, auc = per_class_ap_auc(y, p)
    return dict(macro_ap=float(np.nanmean(ap)), macro_auc=float(np.nanmean(auc)), mean_brier=float(((p - y) ** 2).mean()))


def run_localizer(name, seed, args, out):
    folder = out / f'{name}_seed{seed}'
    command = [sys.executable, str(Path(__file__).with_name(SCRIPTS[name])), '--split-seed', str(seed),
               '--no-image-prob-variant', '--n-boot', str(args.localizer_n_boot), '--output', str(folder),
               '--partitions', args.partitions, '--boxes', args.boxes, '--png', args.png]
    if name == 'level2':
        command += ['--cache-dir', args.cache_dir, '--latency-images', '0']
    if name == 'level1':
        command += ['--jobs', str(args.jobs)]
    if args.skip_split_check:
        command.append('--skip-split-check')
    started = time.perf_counter()
    done = subprocess.run(command, capture_output=True, text=True)
    (out / 'logs').mkdir(exist_ok=True)
    (out / 'logs' / f'{name}_seed{seed}.log').write_text(done.stdout + done.stderr, encoding='utf-8')
    if done.returncode:
        raise RuntimeError(f'{name} seed {seed} failed; see {out / "logs" / f"{name}_seed{seed}.log"}')
    result = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))['results']['heatmap']
    return dict(mAP_iou_0_4=result['iou_0.4']['mAP'], mAP_iou_0_5=result['iou_0.5']['mAP'],
                seconds=time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--cache-dir', default='data/cache')
    parser.add_argument('--hog-cache', default=str(ROOT / 'results/baseline/hog_features.npz'))
    parser.add_argument('--frozen-cache', default=str(ROOT / 'results/transfer/frozen_features.npz'))
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--localizers', nargs='*', default=['level2'], choices=['level1', 'level2'])
    parser.add_argument('--localizer-n-boot', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--output', default='results/phase6')
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    args = parser.parse_args()
    started = time.perf_counter()
    import torch
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    original = load_partitions(args.partitions)
    report = dict(split_check='skipped (synthetic test)' if args.skip_split_check else verify_split(original),
                  seeds=args.seeds, localizers=args.localizers)
    caches = dict(baseline=load_cache(args.hog_cache, original), transfer=load_cache(args.frozen_cache, original))
    fits = dict(baseline=fit_predict_baseline, transfer=fit_predict_transfer)
    original_tune = set(original.image_id[original.split.eq('tune')])

    rows, support_rows = [], []
    for seed in args.seeds:
        frame = resplit(original, seed)
        train = frame.split.eq('train').to_numpy()
        tune = frame.split.eq('tune').to_numpy()
        y = frame[LABEL_COLUMNS].to_numpy()
        overlap = len(original_tune & set(frame.image_id[tune])) / tune.sum()
        support_rows.append(dict(seed=seed, n_train=int(train.sum()), n_tune=int(tune.sum()), overlap_with_original_tune=overlap,
                                 **{f'tune_pos_{c}': int(y[tune, c].sum()) for c in range(N_CLASSES)}))
        for name, fit in fits.items():
            t0 = time.perf_counter()
            p = fit(caches[name][train], y[train], caches[name][tune])
            rows.append(dict(seed=seed, model=name, **classification_metrics(y[tune], p), seconds=time.perf_counter() - t0))
            print(json.dumps(rows[-1]), flush=True)
        for name in args.localizers:
            rows.append(dict(seed=seed, model=name, **run_localizer(name, seed, args, out)))
            print(json.dumps(rows[-1]), flush=True)
    per_split = pd.DataFrame(rows)
    per_split.to_csv(out / 'per_split.csv', index=False)
    pd.DataFrame(support_rows).to_csv(out / 'tune_support_per_split.csv', index=False)

    metrics = [m for m in ['macro_ap', 'macro_auc', 'mean_brier', 'mAP_iou_0_4', 'mAP_iou_0_5'] if m in per_split]
    summary = []
    for model, part in per_split.groupby('model', sort=False):
        for metric in metrics:
            values = part[metric].dropna()
            if len(values):
                summary.append(dict(model=model, metric=metric, n_splits=len(values), mean=float(values.mean()),
                                    sd=float(values.std(ddof=1)) if len(values) > 1 else None, min=float(values.min()),
                                    max=float(values.max()), original_split=float(part.loc[part.seed == SEED, metric].iloc[0])
                                    if (part.seed == SEED).any() and part.loc[part.seed == SEED, metric].notna().any() else None))
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)

    ranking = {}
    for metric, group in [(m, ['baseline', 'transfer']) for m in ['macro_ap', 'macro_auc', 'mean_brier']] + \
                         [(m, args.localizers) for m in ['mAP_iou_0_4', 'mAP_iou_0_5'] if len(args.localizers) > 1]:
        table = per_split[per_split.model.isin(group)].pivot(index='seed', columns='model', values=metric)
        best = table.idxmin(axis=1) if metric in LOWER_IS_BETTER else table.idxmax(axis=1)
        ranking[metric] = dict(best_per_split={int(k): v for k, v in best.items()},
                               holds_on_every_split=bool(best.nunique() == 1), winner=best.mode().iloc[0],
                               margin_per_split={int(k): float(abs(r[group[1]] - r[group[0]])) for k, r in table.iterrows()})
    report.update(ranking=ranking, figure=make_figure(per_split, metrics, out / 'figures' / 'split_sensitivity.png'),
                  wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'run.json', report)
    print(json.dumps(report, indent=2))


COLORS = {'baseline': '#2a78d6', 'transfer': '#eb6834', 'level1': '#1baf7a', 'level2': '#6250d6'}
MARKERS = {'baseline': 'o', 'transfer': 's', 'level1': '^', 'level2': 'D'}
LABELS = {'macro_ap': 'Macro AP', 'macro_auc': 'Macro AUC', 'mean_brier': 'Mean Brier (lower is better)',
          'mAP_iou_0_4': 'mAP @ IoU 0.4', 'mAP_iou_0_5': 'mAP @ IoU 0.5'}


def make_figure(per_split, metrics, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.8), constrained_layout=True)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        part = per_split.dropna(subset=[metric])
        models = list(dict.fromkeys(part.model))
        for k, model in enumerate(models):
            rows = part[part.model == model]
            values = rows[metric].to_numpy()
            jitter = np.linspace(-.12, .12, len(values))
            original = (rows.seed == SEED).to_numpy()
            ax.scatter((k + jitter)[~original], values[~original], color=COLORS.get(model), marker=MARKERS.get(model, 'o'), s=40, zorder=3)
            ax.scatter((k + jitter)[original], values[original], facecolors='none', edgecolors=COLORS.get(model),
                       marker=MARKERS.get(model, 'o'), s=60, linewidths=1.8, zorder=3)
            mean, sd = values.mean(), values.std(ddof=1) if len(values) > 1 else 0
            ax.errorbar(k + .3, mean, yerr=sd, fmt='_', color='#52514e', markersize=14, capsize=3, linewidth=1.2)
        ax.set_xticks(range(len(models)), [m.capitalize() for m in models])
        ax.set_xlim(-.5, len(models) - .3)
        ax.set_title(LABELS[metric], fontsize=10)
        ax.grid(axis='y', color='#e4e3df', linewidth=.6)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
    fig.suptitle('Split sensitivity: one point per train/tune split; hollow = original split (seed 7057); grey bar = mean ± sd',
                 fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.as_posix()


if __name__ == '__main__':
    main()
