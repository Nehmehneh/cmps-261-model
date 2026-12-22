"""Phase 5: where do the classifiers (and localizers) fail? Tune split only; descriptive, not causal.

1. AP vs support: per-class tune AP (bootstrap 95% CI) against train positives, Spearman correlation.
2. Lesion size: for each class, positive tune images with a majority consensus box are split into
   terciles of their largest box's area fraction *within that class* (classes differ by orders of
   magnitude in box size, so pooled terciles would mostly encode class). Per tercile: AP of that
   tercile's positives against all negatives of the class, and the positives' mean probability.
   Majority-positive images without a consensus box form their own group. If Phase 4 predictions
   exist, also localization recall per box-size tercile (a GT box counts as found if any predicted
   box of its class in that image has IoU >= 0.4).
3. Reader agreement: every tune image-class pair is grouped by its vote (k of n readers, e.g. 0/3..3/3);
   per group the probability distribution, the positive (majority) rate and Brier.
4. Image quality proxies on the images the classifiers saw (data/processed/images): pixel std,
   mean brightness, Laplacian variance (sharpness), near-black border fraction (share of pixels
   < 0.05 in the outer 5% frame). Tune quintiles of each; macro AP and Brier per quintile.
5. results/high_error_examples.csv extended with all of these attributes (original file untouched).
Brier uses the saved models' raw probabilities (what the progress report scored).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

from common import (CLASS_NAMES, LABEL_COLUMNS, N_CLASSES, SEED, bootstrap_indices, bootstrap_summary,
                    load_partitions, per_class_ap_auc, verify_split, write_json)
from localization_metrics import iou

COLORS = {'baseline': '#2a78d6', 'transfer': '#eb6834',        # dataviz reference slots 1-2
          'classifier_l1': '#2a78d6', 'classifier_l2': '#eb6834'}
MARKERS = {'baseline': 'o', 'transfer': 's', 'classifier_l1': 'o', 'classifier_l2': 's'}
# Localizers in a fixed order and colour (dataviz reference slots); the location prior is the grey reference.
LOCALIZER_ORDER = ['location_prior', 'level1', 'level1_peak', 'level2', 'level2_peak', 'localizer_l1', 'localizer_l2']
LOCALIZER_COLORS = {'location_prior': '#8a8984', 'level1': '#1baf7a', 'level1_peak': '#eda100',
                    'level2': '#6250d6', 'level2_peak': '#e87ba4', 'localizer_l1': '#1baf7a', 'localizer_l2': '#6250d6'}
LOCALIZER_LABELS = {'location_prior': 'Location prior', 'level1': 'Level 1', 'level1_peak': 'Level 1 + peak decoder',
                    'level2': 'Level 2', 'level2_peak': 'Level 2 + peak decoder',
                    'localizer_l1': 'Localizer L1 (locked)', 'localizer_l2': 'Localizer L2 (locked)'}
MODEL_LABELS = {'classifier_l1': 'Classifier L1 (HOG LR)', 'classifier_l2': 'Classifier L2 (fine-tuned)'}
PROXIES = ['pixel_std', 'mean_brightness', 'laplacian_variance', 'black_border_fraction']
MIN_TERCILE_IMAGES = 15


def quality_proxies(path, border=.05):
    with Image.open(path) as opened:
        image = np.asarray(opened.convert('L'), dtype=np.float64) / 255
    h, w = image.shape
    bh, bw = max(1, int(round(h * border))), max(1, int(round(w * border)))
    frame = np.ones_like(image, dtype=bool)
    frame[bh:h - bh, bw:w - bw] = False
    return dict(pixel_std=float(image.std()), mean_brightness=float(image.mean()),
                laplacian_variance=float(ndimage.laplace(image).var()),
                black_border_fraction=float((image[frame] < .05).mean()))


def subset_metrics(y, p):
    ap, _ = per_class_ap_auc(y, p)
    defined = np.isfinite(ap)
    return dict(n_images=int(len(y)), macro_ap=float(np.nanmean(ap)) if defined.any() else None,
                classes_with_positives=int(defined.sum()), mean_brier=float(((p - y) ** 2).mean()))


def agreement_groups(votes, readers):
    k = np.rint(votes * readers[:, None]).astype(int)
    return np.char.add(np.char.add(k.astype(str), '/'), np.broadcast_to(readers[:, None], k.shape).astype(str))


def largest_box_fraction(boxes):
    if boxes is None or not len(boxes):
        return {}
    return boxes.groupby(['image_id', 'class_id']).area_fraction.max().to_dict()


def localization_recall_by_size(boxes, prediction_files, tune_ids):
    rows = []
    truth = boxes[boxes.image_id.isin(tune_ids)].copy()
    if not len(truth):
        return pd.DataFrame()
    truth['size_tercile'] = None
    for c, part in truth.groupby('class_id'):
        if len(part) >= MIN_TERCILE_IMAGES:
            truth.loc[part.index, 'size_tercile'] = pd.qcut(part.area_fraction.rank(method='first'), 3,
                                                            labels=['small', 'medium', 'large']).astype(str)
    coords = ['x_min', 'y_min', 'x_max', 'y_max']
    for name, path in prediction_files.items():
        predictions = pd.read_csv(path)
        grouped = {key: part[coords].to_numpy(float) for key, part in predictions.groupby(['image_id', 'class_id'])}
        found = np.array([bool(len(grouped.get((r.image_id, r.class_id), [])))
                          and float(iou(np.array([r.x_min, r.y_min, r.x_max, r.y_max]),
                                        grouped[(r.image_id, r.class_id)]).max()) >= .4
                          for r in truth.itertuples()])
        t = truth.assign(found=found)
        for (c, tercile), part in t.dropna(subset=['size_tercile']).groupby(['class_id', 'size_tercile']):
            rows.append(dict(localizer=name, breakdown='box size', class_id=int(c), class_name=CLASS_NAMES[int(c)],
                             group=tercile, boxes=len(part), recall_at_iou_0_4=float(part.found.mean()),
                             median_area_fraction=float(part.area_fraction.median())))
        # Location agreement: every majority box has >= 2 readers; 3 = all readers' boxes clustered together.
        for (c, readers), part in t.groupby(['class_id', 'n_readers']):
            rows.append(dict(localizer=name, breakdown='readers agreeing on the location', class_id=int(c),
                             class_name=CLASS_NAMES[int(c)], group=f'{int(readers)}/3 readers', boxes=len(part),
                             recall_at_iou_0_4=float(part.found.mean()), median_area_fraction=float(part.area_fraction.median())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--predictions', nargs='+', default=['baseline=results/baseline/tuning_predictions.npz',
                                                             'transfer=results/transfer/tuning_predictions.npz'])
    parser.add_argument('--localizer-predictions', nargs='*', default=[
        'level1=results/phase4/level1/tune_predictions_heatmap.csv',
        'level2=results/phase4/level2/tune_predictions_heatmap.csv',
        'level1_peak=results/phase5/mitigation/tune_predictions_level1_peak_heatmap.csv',
        'level2_peak=results/phase5/mitigation/tune_predictions_level2_peak_heatmap.csv',
        'location_prior=results/phase4/prior/tune_predictions_prior_x_transfer_prob.csv'])
    parser.add_argument('--high-errors', default='results/high_error_examples.csv')
    parser.add_argument('--output', default='results/phase5')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.output)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    frame = load_partitions(args.partitions)
    report = dict(split_check='skipped (synthetic test)' if args.skip_split_check else verify_split(frame), skipped=[])
    labels = frame.set_index('image_id')

    models = {}
    for item in args.predictions:
        name, path = item.split('=', 1)
        saved = np.load(path)
        models[name] = dict(ids=saved['image_ids'].astype(str), p=saved['p'].astype(float), y=saved['y'].astype(int))
    ids = next(iter(models.values()))['ids']
    for name, m in models.items():
        if not np.array_equal(m['ids'], ids):
            raise ValueError(f'{name} predictions are for different images')
        if set(labels.loc[ids, 'split']) != {'tune'} or not np.array_equal(labels.loc[ids, LABEL_COLUMNS].to_numpy(), m['y']):
            raise ValueError(f'{name} predictions do not match the tune labels in the partitions')
    y = labels.loc[ids, LABEL_COLUMNS].to_numpy()
    votes = labels.loc[ids, [f'vote_{c}' for c in range(N_CLASSES)]].to_numpy(float)
    readers = labels.loc[ids, 'reader_count'].to_numpy(int)
    train_support = frame.loc[frame.split.eq('train'), LABEL_COLUMNS].sum().to_numpy()
    tune_support = y.sum(0)

    boxes = pd.read_csv(args.boxes) if Path(args.boxes).exists() else None
    if boxes is None:
        report['skipped'].append(f'lesion size: {args.boxes} missing (run consensus_boxes.py)')
    largest = largest_box_fraction(boxes)

    # 1. AP vs support ------------------------------------------------------------
    indices = bootstrap_indices(len(ids), args.n_boot, SEED)
    support_rows = []
    for name, m in models.items():
        summary = bootstrap_summary(y, m['p'], indices)
        for r in summary['per_class']:
            c = r['class_id']
            support_rows.append(dict(model=name, class_id=c, class_name=CLASS_NAMES[c], train_positives=int(train_support[c]),
                                     tune_positives=int(tune_support[c]), low_support=bool(tune_support[c] < 20),
                                     average_precision=r['average_precision'], ap_ci_low=r['ap_ci_low'], ap_ci_high=r['ap_ci_high']))
    support = pd.DataFrame(support_rows)
    support.to_csv(out / 'ap_vs_support.csv', index=False)
    report['spearman_train_positives_vs_ap'] = {
        name: dict(zip(['rho', 'p_value'], map(float, spearmanr(part.train_positives, part.average_precision))),
                   classes=int(len(part)))
        for name, part in support.dropna(subset=['average_precision']).groupby('model')}

    # 2. Lesion size ----------------------------------------------------------------
    size_rows = []
    if boxes is not None:
        for c in range(N_CLASSES):
            fraction = np.array([largest.get((i, c), np.nan) for i in ids])
            positive = y[:, c] == 1
            with_box = positive & np.isfinite(fraction)
            groups = {'no consensus box': positive & ~np.isfinite(fraction)}
            if with_box.sum() >= MIN_TERCILE_IMAGES:
                tercile = pd.qcut(pd.Series(fraction[with_box]).rank(method='first'), 3, labels=['small', 'medium', 'large'])
                for t in ['small', 'medium', 'large']:
                    mask = np.zeros(len(ids), bool)
                    mask[np.flatnonzero(with_box)[tercile.to_numpy() == t]] = True
                    groups[t] = mask
            for group, mask in groups.items():
                if not mask.any():
                    continue
                keep = mask | (y[:, c] == 0)
                for name, m in models.items():
                    ap, _ = per_class_ap_auc(y[keep][:, [c]], m['p'][keep][:, [c]])
                    size_rows.append(dict(model=name, class_id=c, class_name=CLASS_NAMES[c], size_group=group,
                                          positives=int(mask.sum()), median_area_fraction=float(np.nanmedian(fraction[mask])) if group != 'no consensus box' else None,
                                          ap_vs_all_negatives=float(ap[0]), mean_probability_positives=float(m['p'][mask, c].mean()),
                                          enough_for_terciles=bool(with_box.sum() >= MIN_TERCILE_IMAGES)))
    sizes = pd.DataFrame(size_rows)
    sizes.to_csv(out / 'lesion_size.csv', index=False)
    localizers = {}
    for item in args.localizer_predictions or []:
        name, path = item.split('=', 1)
        if Path(path).exists():
            localizers[name] = path
        else:
            report['skipped'].append(f'localization recall for {name}: {path} missing')
    recall = localization_recall_by_size(boxes, localizers, ids) if boxes is not None and localizers else pd.DataFrame()
    recall.to_csv(out / 'localization_recall_by_size.csv', index=False)

    # 3. Reader agreement -------------------------------------------------------------
    group = agreement_groups(votes, readers)
    agreement_rows = []
    for name, m in models.items():
        for g in sorted(np.unique(group), key=lambda s: (int(s.split('/')[1]), int(s.split('/')[0]))):
            mask = group == g
            p, target = m['p'][mask], y[mask]
            agreement_rows.append(dict(model=name, readers_marking=g, pairs=int(mask.sum()), majority_positive_rate=float(target.mean()),
                                       mean_probability=float(p.mean()), **{f'p_q{int(q * 100)}': float(np.quantile(p, q)) for q in [.1, .25, .5, .75, .9]},
                                       brier=float(((p - target) ** 2).mean())))
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(out / 'reader_agreement.csv', index=False)

    # 4. Image quality --------------------------------------------------------------
    t0 = time.perf_counter()
    quality = pd.DataFrame([dict(image_id=i, **quality_proxies(Path(args.images) / f'{i}.png')) for i in ids]).set_index('image_id')
    report['quality_seconds'] = time.perf_counter() - t0
    quality_rows = []
    report['quality_bins'] = {}
    for proxy in PROXIES:
        # Bin on values (not ranks) so tied values never split across bins; tied edges merge bins.
        codes, edges = pd.qcut(quality[proxy], 5, labels=False, retbins=True, duplicates='drop')
        bins = int(codes.nunique())
        report['quality_bins'][proxy] = dict(bins=bins, edges=[float(e) for e in edges])
        if bins < 2:
            report['skipped'].append(f'{proxy}: too little variation for quintiles (all values tied)')
            continue
        quintile = ('Q' + (codes.astype(int) + 1).astype(str)).where(codes.notna())
        quality[f'{proxy}_quintile'] = quintile
        for q in sorted(quintile.dropna().unique()):
            mask = (quintile == q).to_numpy()
            for name, m in models.items():
                quality_rows.append(dict(model=name, proxy=proxy, quintile=q, proxy_min=float(quality.loc[mask, proxy].min()),
                                         proxy_max=float(quality.loc[mask, proxy].max()), **subset_metrics(y[mask], m['p'][mask])))
    quality_table = pd.DataFrame(quality_rows)
    quality_table.to_csv(out / 'image_quality.csv', index=False)
    quality.to_csv(out / 'image_quality_per_image.csv')

    # 5. Extended high-error examples -----------------------------------------------
    if Path(args.high_errors).exists():
        errors = pd.read_csv(args.high_errors)
        position = {i: k for k, i in enumerate(ids)}
        unknown = set(errors.image_id) - set(position)
        if unknown:
            raise ValueError(f'{len(unknown)} high-error images are not tune images')
        rows = [position[i] for i in errors.image_id]
        errors['class_name'] = [CLASS_NAMES[int(c)] for c in errors.class_id]
        errors['vote_fraction'] = votes[rows, errors.class_id]
        errors['readers_marking'] = group[rows, errors.class_id]
        errors['largest_box_area_fraction'] = [largest.get((i, int(c))) for i, c in zip(errors.image_id, errors.class_id)]
        errors = errors.join(quality, on='image_id')
        errors.to_csv(out / 'high_error_examples_extended.csv', index=False)
        report['high_error_examples'] = int(len(errors))
    else:
        report['skipped'].append(f'high-error extension: {args.high_errors} missing')

    report['figures'] = make_figures(support, sizes, recall, agreement, quality_table, models, out / 'figures')
    report['wall_clock_seconds'] = time.perf_counter() - started
    write_json(out / 'run.json', report)
    print(json.dumps(report, indent=2))


def _style(ax):
    ax.grid(color='#e4e3df', linewidth=.6)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


def make_figures(support, sizes, recall, agreement, quality, models, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    written = []
    names = list(models)

    # Classes as rows, sorted by training positives (no label collisions); AP with 95% CI on x.
    reference = support[support.model == names[0]].sort_values('train_positives').reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(reference) + 1.6), constrained_layout=True)
    for k, name in enumerate(names):
        part = support[support.model == name].set_index('class_id').loc[reference.class_id]
        rows = np.arange(len(reference)) + (k - (len(names) - 1) / 2) * .25
        ax.errorbar(part.average_precision, rows, xerr=[part.average_precision - part.ap_ci_low, part.ap_ci_high - part.average_precision],
                    fmt=MARKERS.get(name, 'o'), color=COLORS.get(name), ecolor=COLORS.get(name), elinewidth=1, capsize=2,
                    markersize=7, label=MODEL_LABELS.get(name, name.capitalize()))
    ax.set_yticks(range(len(reference)), [f'{r.class_name} ({r.train_positives:,} / {r.tune_positives}){" *" if r.low_support else ""}'
                                          for r in reference.itertuples()])
    rho = ', '.join(f"{n} {v['rho']:.2f}" for n, v in self_spearman(support).items())
    ax.set(xlim=(-.02, 1.02), xlabel='Tune average precision (95% bootstrap CI)',
           title=f'Per-class tune AP, sorted by training positives (train / tune positives)\n'
                 f'* fewer than 20 tune positives;  Spearman rho (train positives, AP): {rho}')
    ax.title.set_fontsize(10)
    ax.legend(frameon=False, loc='lower right')
    _style(ax)
    written.append(_save(fig, folder / 'ap_vs_support.png', plt))

    if len(sizes):
        groups = ['small', 'medium', 'large', 'no consensus box']
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
        terciled = sizes[sizes.enough_for_terciles]
        for k, name in enumerate(names):
            part = terciled[terciled.model == name].groupby('size_group').ap_vs_all_negatives.mean().reindex(groups)
            axes[0].bar(np.arange(4) + (k - .5) * .38, part.to_numpy(), width=.36, color=COLORS.get(name), label=MODEL_LABELS.get(name, name.capitalize()))
        axes[0].set_xticks(range(4), ['Small', 'Medium', 'Large', 'No consensus\nbox'])
        axes[0].set(ylim=(0, 1.2), yticks=np.arange(0, 1.01, .2), ylabel='Mean per-class AP (group positives vs all negatives)',
                    title=f'Classification by lesion size\n(within-class terciles; classes with >= {MIN_TERCILE_IMAGES} boxed positives: {terciled.class_id.nunique()})')
        axes[0].legend(frameon=False, ncol=2, loc='upper left')
        _style(axes[0])
        panels = [(axes[1], 'box size', ['small', 'medium', 'large'], ['Small', 'Medium', 'Large'],
                   'Localization recall by box size (within-class terciles)'),
                  (axes[2], 'readers agreeing on the location', ['2/3 readers', '3/3 readers'], ['2 of 3 readers', '3 of 3 readers'],
                   'Localization recall by readers agreeing on the location')]
        for ax, breakdown, keys, labels, title in panels:
            part = recall[recall.breakdown == breakdown] if len(recall) else recall
            if not len(part):
                ax.text(.5, .5, 'Localization predictions not available', ha='center', va='center', color='#52514e')
                ax.set_axis_off()
                continue
            localizers = [n for n in LOCALIZER_ORDER if n in set(part.localizer)] + sorted(set(part.localizer) - set(LOCALIZER_ORDER))
            width = .8 / len(localizers)
            for k, name in enumerate(localizers):
                mean = part[part.localizer == name].groupby('group').recall_at_iou_0_4.mean().reindex(keys)
                ax.bar(np.arange(len(keys)) + (k - (len(localizers) - 1) / 2) * width, mean.to_numpy(), width=width * .92,
                       color=LOCALIZER_COLORS.get(name, '#52514e'), label=LOCALIZER_LABELS.get(name, name))
            ax.set_xticks(range(len(keys)), labels)
            ax.set(ylim=(0, 1.15), yticks=np.arange(0, 1.01, .2), ylabel='Mean per-class recall at IoU 0.4 (majority boxes)',
                   title=title)
            ax.legend(frameon=False, ncol=2, loc='upper left', fontsize=8)
            _style(ax)
        written.append(_save(fig, folder / 'lesion_size.png', plt))

    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4.2), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        part = agreement[agreement.model == name].reset_index(drop=True)
        stats = [dict(med=r.p_q50, q1=r.p_q25, q3=r.p_q75, whislo=r.p_q10, whishi=r.p_q90, label=f'{r.readers_marking}\n(n={r.pairs:,})')
                 for r in part.itertuples()]
        ax.bxp(stats, showfliers=False, patch_artist=True, boxprops=dict(facecolor=COLORS.get(name), alpha=.35),
               medianprops=dict(color=COLORS.get(name), linewidth=2))
        for k, r in enumerate(part.itertuples(), start=1):
            ax.annotate(f'Brier {r.brier:.3f}', (k, r.p_q90), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8, color='#52514e')
        ax.set(title=f'{MODEL_LABELS.get(name, name.capitalize())}: probability by readers marking the class', xlabel='Readers who marked the class',
               ylabel='Predicted probability (box 25-75%, whiskers 10-90%)', ylim=(0, 1.05))
        _style(ax)
    written.append(_save(fig, folder / 'reader_agreement.png', plt))

    fig, axes = plt.subplots(2, len(PROXIES), figsize=(4 * len(PROXIES), 6.5), constrained_layout=True)
    for j, proxy in enumerate(PROXIES):
        for i, metric in enumerate(['macro_ap', 'mean_brier']):
            ax = axes[i, j]
            if not (quality.proxy == proxy).any():
                ax.text(.5, .5, 'Too little variation\nfor quintiles', ha='center', va='center', color='#52514e', transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xticks(range(1, 6), [f'Q{k}' for k in range(1, 6)])
                ax.set_xlim(.6, 5.4)
            for name in names:
                part = quality[(quality.model == name) & (quality.proxy == proxy)]
                positions = part.quintile.str[1:].astype(int)          # fixed Q1..Q5 positions so both rows align
                ax.plot(positions, part[metric], marker=MARKERS.get(name, 'o'), color=COLORS.get(name), linewidth=2,
                        markersize=7, label=MODEL_LABELS.get(name, name.capitalize()))
            ax.set(title=proxy.replace('_', ' ').capitalize() if i == 0 else None, xlabel='Quintile (Q1 = lowest; tied edges merged)' if i else None,
                   ylabel=('Macro AP' if metric == 'macro_ap' else 'Mean Brier') if j == 0 else None)
            _style(ax)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Tune performance by image-quality proxy quintile', fontsize=11)
    written.append(_save(fig, folder / 'image_quality.png', plt))
    return written


def self_spearman(support):
    out = {}
    for name, part in support.dropna(subset=['average_precision']).groupby('model', sort=False):
        out[name] = dict(rho=float(spearmanr(part.train_positives, part.average_precision)[0]))
    return out


def _save(fig, path, plt):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.as_posix()


if __name__ == '__main__':
    main()
