"""Phase 2: how the annotation-aggregation target (majority / union / soft votes) affects both models.

Training targets (train split only, selected configurations from the progress report):
  majority  y_c      at least 2 of 3 distinct readers marked the class (project's primary target)
  union     union_c  any reader marked the class
  soft      vote_c   fraction of distinct readers who marked the class
Baseline soft fit: each image enters as a positive copy weighted v and a negative copy weighted 1-v,
with class balancing computed from those weights. For hard labels this is exactly
class_weight='balanced'; the script checks that numerically (soft_implementation_check).
Transfer soft fit: BCEWithLogitsLoss takes soft targets directly (same recipe as Phase 1).

Evaluation on tune (no selection is made here, and the evaluation split is never loaded):
  vs majority labels  - primary, so the three training targets are compared on one yardstick
  vs union labels     - secondary
  vs vote fractions   - "soft Brier" (mean squared error to the reader vote fraction)
Note: union-trained models predict the union event, so their Brier against majority labels is expected
to be worse by construction; compare them on AP/AUC first.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CLASS_NAMES, LABEL_COLUMNS, N_CLASSES, ROOT, SEED, bootstrap_indices, bootstrap_summary,
                    expected_calibration_error, load_partitions, near_duplicate_exclusions,
                    paired_bootstrap_difference, per_class_ap_auc, timer, verify_split, write_json)

TARGETS = {'majority': 'y_{}', 'union': 'union_{}', 'soft': 'vote_{}'}
MODELS = ['baseline', 'transfer']
LOW_SUPPORT = 20
BASELINE_C = .001


def target_matrix(frame, target):
    return frame[[TARGETS[target].format(c) for c in range(N_CLASSES)]].to_numpy(dtype=float)


# ---------------------------------------------------------------- model fitting

def fit_predict_baseline_soft(x_tr, v_tr, x_te, C=BASELINE_C):
    """Weighted logistic regression on (positive copy, weight v) + (negative copy, weight 1-v), balanced."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x_tr)
    xs, xt = scaler.transform(x_tr), scaler.transform(x_te)
    n = len(xs)
    out = []
    for c in range(v_tr.shape[1]):
        v = v_tr[:, c]
        pos_total, neg_total = v.sum(), (1 - v).sum()
        if pos_total == 0 or neg_total == 0:
            out.append(np.full(len(xt), v.mean()))
            continue
        pos_rows, neg_rows = np.flatnonzero(v > 0), np.flatnonzero(v < 1)
        rows = np.r_[pos_rows, neg_rows]
        labels = np.r_[np.ones(len(pos_rows)), np.zeros(len(neg_rows))]
        # 'balanced' = n_samples / (n_classes * class_total), with soft class totals.
        weights = np.r_[v[pos_rows] * n / (2 * pos_total), (1 - v[neg_rows]) * n / (2 * neg_total)]
        model = LogisticRegression(C=C, max_iter=1000, solver='lbfgs', random_state=SEED)
        model.fit(xs[rows], labels, sample_weight=weights)
        out.append(model.predict_proba(xt)[:, 1])
    return np.column_stack(out)


def fit_predict(model, target, x_tr, y_tr, x_te):
    if model == 'baseline':
        if target == 'soft':
            return fit_predict_baseline_soft(x_tr, y_tr, x_te)
        from train_baseline import fit_models, predict
        return predict(fit_models(x_tr, y_tr.astype(int), BASELINE_C), x_te)
    from phase1_evaluation import fit_predict_transfer
    return fit_predict_transfer(x_tr.astype(np.float32), y_tr.astype(np.float32), x_te.astype(np.float32))


def load_cache(path, frame):
    saved = np.load(path)
    if not np.array_equal(saved['ids'].astype(str), frame.image_id.to_numpy(dtype=str)):
        raise ValueError(f'{path} does not match the fixed train+tune partitions')
    return saved['x']


# ---------------------------------------------------------------- statistics of the targets

def target_statistics(frame):
    rows = []
    for split in ['train', 'tune']:
        part = frame[frame.split.eq(split)]
        maj, uni, soft = (target_matrix(part, t) for t in TARGETS)
        for c in range(N_CLASSES):
            union_pos = uni[:, c] == 1
            rows.append(dict(split=split, class_id=c, class_name=CLASS_NAMES[c], n=len(part),
                majority_positives=int(maj[:, c].sum()), union_positives=int(uni[:, c].sum()),
                union_only=int((union_pos & (maj[:, c] == 0)).sum()),
                majority_share_of_union=float(maj[:, c].sum() / max(uni[:, c].sum(), 1)),
                mean_vote_among_union_positives=float(soft[union_pos, c].mean()) if union_pos.any() else None,
                majority_prevalence=float(maj[:, c].mean()), union_prevalence=float(uni[:, c].mean()),
                mean_soft_target=float(soft[:, c].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--output', default='results/phase2')
    parser.add_argument('--hog-cache', default=str(ROOT / 'results/baseline/hog_features.npz'))
    parser.add_argument('--frozen-cache', default=str(ROOT / 'results/transfer/frozen_features.npz'))
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.output)
    (out / 'predictions').mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(4)

    frame = load_partitions(args.partitions)
    run = dict(split_check=verify_split(frame) if not args.skip_split_check else 'skipped (synthetic test)')
    needed = [TARGETS[t].format(c) for t in TARGETS for c in range(N_CLASSES)] + ['disagreement']
    absent = [c for c in needed if c not in frame.columns]
    if absent:
        raise KeyError(f'partitions lack target columns: {absent[:5]}')
    soft_all = target_matrix(frame, 'soft')
    if not np.array_equal(target_matrix(frame, 'majority'), (soft_all > .5).astype(float)):
        raise ValueError('majority labels are not vote > 0.5; partitions inconsistent with audit_annotations.py')
    if not np.array_equal(target_matrix(frame, 'union'), (soft_all > 0).astype(float)):
        raise ValueError('union labels are not vote > 0; partitions inconsistent with audit_annotations.py')

    stats = target_statistics(frame)
    stats.to_csv(out / 'target_statistics.csv', index=False)
    run['reader_count_distribution'] = {int(k): int(v) for k, v in frame.reader_count.value_counts().sort_index().items()} \
        if 'reader_count' in frame.columns else None

    train = frame.split.eq('train').to_numpy()
    tune = frame.split.eq('tune').to_numpy()
    tune_ids = frame.loc[tune, 'image_id'].to_numpy(dtype=str)
    eval_targets = {t: target_matrix(frame.loc[tune], t) for t in TARGETS}
    y_major = eval_targets['majority'].astype(int)
    y_union = eval_targets['union'].astype(int)
    disagreement = frame.loc[tune, 'disagreement'].to_numpy(dtype=bool)
    caches = dict(baseline=Path(args.hog_cache), transfer=Path(args.frozen_cache))

    timings, predictions = {}, {}
    for model in MODELS:
        x = load_cache(caches[model], frame)
        for target in TARGETS:
            key = f'{model}_{target}_fit_predict_seconds'
            with timer(timings, key):
                predictions[(model, target)] = fit_predict(model, target, x[train], target_matrix(frame.loc[train], target), x[tune])
            print(f'{model} / {target}: {timings[key]:.1f}s', flush=True)
            np.savez_compressed(out / 'predictions' / f'tune_{model}_{target}.npz', image_ids=tune_ids,
                                p=predictions[(model, target)], y_majority=y_major, y_union=y_union,
                                vote=eval_targets['soft'])
        # Majority-trained refit must reproduce the saved Phase-0 model on tune.
        stored = np.load(ROOT / f'results/{model}/tuning_predictions.npz')
        same = np.array_equal(stored['image_ids'].astype(str), tune_ids)
        run[f'{model}_majority_vs_saved_max_abs_diff'] = float(np.abs(predictions[(model, 'majority')] - stored['p']).max()) \
            if same else 'not comparable (different tune ids)'
    # The weighted soft implementation on hard majority labels must equal class_weight='balanced'.
    x = load_cache(caches['baseline'], frame)
    with timer(timings, 'soft_implementation_check_seconds'):
        hard_via_soft = fit_predict_baseline_soft(x[train], target_matrix(frame.loc[train], 'majority'), x[tune])
    run['soft_implementation_check_max_abs_diff'] = float(np.abs(hard_via_soft - predictions[('baseline', 'majority')]).max())

    indices = bootstrap_indices(len(tune_ids), args.n_boot, SEED)
    support = {'majority': y_major.sum(0), 'union': y_union.sum(0)}
    comparison, per_class, boot = [], [], {}
    for (model, target), p in predictions.items():
        for eval_name, y in [('majority', y_major), ('union', y_union)]:
            with timer(timings, f'bootstrap_{model}_{target}_vs_{eval_name}_seconds'):
                summary = bootstrap_summary(y, p, indices)
            boot[f'{model}/{target}/vs_{eval_name}'] = {k: v for k, v in summary.items() if not k.startswith('_')}
            low = support[eval_name] < LOW_SUPPORT
            ap = np.array([r['average_precision'] for r in summary['per_class']])
            brier = ((p - y) ** 2).mean(0)
            ece = np.array([expected_calibration_error(y[:, c], p[:, c]) for c in range(N_CLASSES)])
            row = dict(model=model, train_target=target, eval_target=eval_name,
                       # "Good at what it was trained for" (union->union, majority->majority) vs. off-target scoring.
                       matched_target=(target == eval_name),
                       macro_ap=summary['macro_ap'], macro_ap_ci_low=summary['macro_ap_ci'][0],
                       macro_ap_ci_high=summary['macro_ap_ci'][1], macro_auc=summary['macro_auc'],
                       macro_auc_ci_low=summary['macro_auc_ci'][0], macro_auc_ci_high=summary['macro_auc_ci'][1],
                       macro_ap_excluding_low_support=float(np.nanmean(ap[~low])),
                       mean_brier=float(brier.mean()), mean_ece=float(ece.mean()),
                       soft_brier_vs_votes=float(((p - eval_targets['soft']) ** 2).mean()),
                       brier_agreement=float(((p - y)[~disagreement] ** 2).mean()),
                       brier_disagreement=float(((p - y)[disagreement] ** 2).mean()),
                       n_agreement=int((~disagreement).sum()), n_disagreement=int(disagreement.sum()),
                       mean_predicted_probability=float(p.mean()), eval_prevalence=float(y.mean()),
                       low_support_classes=';'.join(str(c) for c in range(N_CLASSES) if low[c]))
            comparison.append(row)
            for c in range(N_CLASSES):
                pc = summary['per_class'][c]
                per_class.append(dict(model=model, train_target=target, eval_target=eval_name, class_id=c,
                    class_name=CLASS_NAMES[c], eval_positives=int(support[eval_name][c]), low_support=bool(low[c]),
                    average_precision=pc['average_precision'], ap_ci_low=pc['ap_ci_low'], ap_ci_high=pc['ap_ci_high'],
                    roc_auc=pc['roc_auc'], brier=float(brier[c]), ece=float(ece[c]),
                    soft_brier_vs_votes=float(((p[:, c] - eval_targets['soft'][:, c]) ** 2).mean()),
                    mean_predicted_probability=float(p[:, c].mean())))

    # Paired: does training on union / soft change AP against the majority target? (same resampled images)
    paired = {}
    for model in MODELS:
        for target in ['union', 'soft']:
            for eval_name, y in [('majority', y_major), ('union', y_union)]:
                paired[f'{model}: {target} - majority (vs {eval_name})'] = paired_bootstrap_difference(
                    y, predictions[(model, 'majority')], predictions[(model, target)], indices)

    # Near-duplicate sensitivity: drop tune images in a cross-split pair with pixel correlation >= 0.97.
    keep = ~np.isin(tune_ids, near_duplicate_exclusions('tune'))
    sensitivity = []
    for (model, target), p in predictions.items():
        for subset, mask in [('all tune', np.ones(len(tune_ids), bool)), ('without near-duplicates', keep)]:
            ap, auc = per_class_ap_auc(y_major[mask], p[mask])
            sensitivity.append(dict(model=model, train_target=target, eval_target='majority', subset=subset,
                                    n_images=int(mask.sum()), macro_ap=float(np.nanmean(ap)), macro_auc=float(np.nanmean(auc)),
                                    mean_brier=float(((p[mask] - y_major[mask]) ** 2).mean())))
    sens = pd.DataFrame(sensitivity)
    full = sens[sens.subset == 'all tune'].reset_index(drop=True)
    reduced = sens[sens.subset != 'all tune'].reset_index(drop=True)
    for metric in ['macro_ap', 'macro_auc', 'mean_brier']:
        reduced[f'delta_{metric}'] = reduced[metric] - full[metric]
    pd.concat([full, reduced]).to_csv(out / 'near_duplicate_sensitivity.csv', index=False)
    run['near_duplicate_sensitivity'] = dict(excluded_tune_images=int((~keep).sum()),
                                             max_abs_delta={k: float(reduced[f'delta_{k}'].abs().max())
                                                            for k in ['macro_ap', 'macro_auc', 'mean_brier']})

    pd.DataFrame(comparison).to_csv(out / 'comparison_targets.csv', index=False)
    pd.DataFrame(per_class).to_csv(out / 'per_class_targets.csv', index=False)
    write_json(out / 'bootstrap.json', dict(n_boot=args.n_boot, seed=SEED, intervals=boot, paired=paired))
    with timer(timings, 'figure_seconds'):
        run['figure'] = make_figure(pd.DataFrame(per_class), out / 'figures' / 'ap_by_training_target.png')
    run.update(timings=timings, wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'run.json', run)
    print(json.dumps(run, indent=2))


COLORS = {'majority': '#2a78d6', 'union': '#eb6834', 'soft': '#1baf7a'}   # dataviz reference slots 1-3
MARKERS = {'majority': 'o', 'union': 's', 'soft': '^'}


def make_figure(per_class, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    data = per_class[per_class.eval_target == 'majority']
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True, constrained_layout=True)
    reference = data[(data.model == 'transfer') & (data.train_target == 'majority')].set_index('class_id')
    order = reference.sort_values('eval_positives').index.tolist()
    labels = [f"{CLASS_NAMES[c]} ({int(reference.loc[c, 'eval_positives'])}){' *' if reference.loc[c, 'low_support'] else ''}"
              for c in order]
    for ax, model in zip(axes, MODELS):
        part = data[data.model == model].set_index(['train_target', 'class_id'])
        for k, target in enumerate(TARGETS):
            values = [part.loc[(target, c), 'average_precision'] for c in order]
            ax.scatter(values, np.arange(len(order)) + (k - 1) * .22, s=40, color=COLORS[target],
                       marker=MARKERS[target], label=f'Trained on {target}', zorder=3)
        ax.set_yticks(range(len(order)), labels)
        ax.set(xlim=(0, 1), xlabel='Average precision vs majority-vote tune labels', title=f'{model.capitalize()} model')
        ax.grid(axis='x', color='#e4e3df', linewidth=.6)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
    axes[1].legend(frameon=False, loc='lower right')
    fig.suptitle('Per-class AP by training target (tune; classes sorted by tune positives in brackets; '
                 '* = fewer than 20 positives)', fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.as_posix()


if __name__ == '__main__':
    main()
