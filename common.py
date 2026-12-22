"""Shared utilities: evaluation-split lock, metrics, bootstrap CIs, calibration error, timing.

The evaluation split is locked. Code that needs labels must go through
`load_partitions`, which drops evaluation rows unless `results/EVAL_UNLOCKED`
exists AND the caller explicitly passes allow_evaluation=True.
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
EVAL_LOCK_FILE = ROOT / 'results' / 'EVAL_UNLOCKED'
SEED = 7057
N_CLASSES = 14
LABEL_COLUMNS = [f'y_{c}' for c in range(N_CLASSES)]
CLASS_NAMES = {int(k): v for k, v in json.loads((ROOT / 'classes.json').read_text(encoding='utf-8')).items()}


class EvaluationLockedError(RuntimeError):
    pass


def load_partitions(path='data/processed/image_partitions.csv', allow_evaluation=False):
    """Read the fixed partitions. Evaluation rows are dropped unless explicitly unlocked.

    Row order of the remaining rows is preserved and the index is reset, so this
    returns exactly what the original `frame[frame.split.isin(['train','tune'])]`
    filtering did (feature caches depend on that order).
    """
    if allow_evaluation and not EVAL_LOCK_FILE.exists():
        raise EvaluationLockedError(
            f'Evaluation rows requested but {EVAL_LOCK_FILE} does not exist. '
            'The evaluation split stays locked until model choices are final.')
    frame = pd.read_csv(path)
    if allow_evaluation:
        return frame
    return frame[frame.split.ne('evaluation')].reset_index(drop=True)


class SplitMismatchError(RuntimeError):
    pass


def verify_split(frame):
    """Check the partitions reproduce the split the saved models were tuned on.

    The tune rows (in order) must have the same image IDs and majority labels as both
    stored tuning_predictions.npz files. Guards against a rebuilt image_partitions.csv
    (e.g. after a re-download) silently differing from the original. Returns a summary dict.
    """
    tune = frame[frame.split.eq('tune')]
    ids = tune.image_id.to_numpy(dtype=str)
    summary = dict(tune_rows=len(ids), train_rows=int(frame.split.eq('train').sum()))
    for name in ['baseline', 'transfer']:
        stored = np.load(ROOT / 'results' / name / 'tuning_predictions.npz')
        same_ids = len(ids) == len(stored['image_ids']) and bool(np.array_equal(ids, stored['image_ids'].astype(str)))
        same_y = same_ids and bool(np.array_equal(tune[LABEL_COLUMNS].to_numpy(), stored['y']))
        summary[name] = dict(ids_match=same_ids, labels_match=same_y)
        if not (same_ids and same_y):
            raise SplitMismatchError(
                f'image_partitions.csv tune rows do not match results/{name}/tuning_predictions.npz '
                f'(ids_match={same_ids}, labels_match={same_y}). Do not run experiments on a different split.')
    summary['passed'] = True
    return summary


def resplit(frame, seed):
    """Phase 6: re-split the train+tune pool; the evaluation split is untouched (never loaded).

    seed == SEED returns the original split unchanged: that split came from a two-stage split over all
    15,000 images (stratified with evaluation labels), which cannot be regenerated without reading them.
    Other seeds draw a new tune set of the same size with the same stratification (any_abnormality).
    """
    if seed == SEED:
        return frame.copy()
    from sklearn.model_selection import train_test_split
    pool = frame[frame.split.isin(['train', 'tune'])]
    _, tune = train_test_split(pool.index, test_size=int(pool.split.eq('tune').sum()), random_state=seed,
                               stratify=pool.any_abnormality)
    out = frame.copy()
    out.loc[pool.index, 'split'] = 'train'
    out.loc[tune, 'split'] = 'tune'
    return out


NEAR_DUPLICATE_THRESHOLD = .97
NEAR_DUPLICATE_PAIRS = ROOT / 'results' / 'audit' / 'near_duplicate_top_cross_split_pairs.csv'


def near_duplicate_exclusions(split, threshold=NEAR_DUPLICATE_THRESHOLD, path=NEAR_DUPLICATE_PAIRS):
    """Image IDs of `split` that are in a cross-split pair with 64x64 pixel correlation >= threshold.

    Used for the near-duplicate sensitivity check (metrics recomputed without these images). Reads only
    image IDs and split names from the audit, so it does not touch evaluation labels.
    """
    pairs = pd.read_csv(path)
    if (pairs.pixel_correlation >= threshold).all():
        raise ValueError(f'{path} holds only the top cross-split pairs and all are >= {threshold}; '
                         'regenerate it with more rows (near_duplicate_check.py) before using this threshold')
    hit = pairs[pairs.pixel_correlation >= threshold]
    return sorted(set(hit.image_id_a[hit.split_a == split]) | set(hit.image_id_b[hit.split_b == split]))


def load_split_assignments(path='data/processed/image_partitions.csv'):
    """Image IDs and split names only (no labels), for leakage audits such as near-duplicate search."""
    return pd.read_csv(path, usecols=['image_id', 'split'])


def assert_no_evaluation_ids(image_ids, path='data/processed/image_partitions.csv'):
    """Raise if any of these IDs belong to the evaluation split (cheap guard for prediction files)."""
    if EVAL_LOCK_FILE.exists():
        return
    splits = load_split_assignments(path).set_index('image_id').split
    hit = splits.reindex(list(image_ids)).eq('evaluation')
    if hit.any():
        raise EvaluationLockedError(f'{int(hit.sum())} evaluation-split IDs found while the split is locked')


# ---------------------------------------------------------------- metrics

def scores(y, p, thresholds=None):
    """Per-class AP, AUC, thresholded F1/precision/recall and Brier (moved from train_baseline.py)."""
    result = []
    for c in range(y.shape[1]):
        target = y[:, c]
        prediction = p[:, c] >= (.5 if thresholds is None else thresholds[c])
        both = len(np.unique(target)) == 2
        result.append(dict(class_id=c, support=int(target.sum()), n=len(target),
            average_precision=float(average_precision_score(target, p[:, c])) if target.sum() > 0 else None,
            roc_auc=float(roc_auc_score(target, p[:, c])) if both else None,
            f1=float(f1_score(target, prediction, zero_division=0)),
            precision=float(precision_score(target, prediction, zero_division=0)),
            recall=float(recall_score(target, prediction, zero_division=0)),
            brier=float(np.mean((target - p[:, c]) ** 2))))
    return result


def fast_average_precision(y, p):
    """AP identical to sklearn.metrics.average_precision_score (step-wise, ties grouped). NaN if no positives."""
    y = np.asarray(y, dtype=bool)
    positives = y.sum()
    if positives == 0:
        return np.nan
    order = np.argsort(-p, kind='mergesort')
    p_sorted, y_sorted = p[order], y[order]
    tps = np.cumsum(y_sorted)
    # Keep the last index of every block of tied scores (sklearn's distinct thresholds).
    last = np.r_[np.flatnonzero(np.diff(p_sorted)), len(p_sorted) - 1]
    tps = tps[last]
    precision = tps / (last + 1)
    recall = tps / positives
    return float(np.sum(np.diff(np.r_[0., recall]) * precision))


def fast_roc_auc(y, p):
    """Rank-based ROC AUC with averaged ties; identical to roc_auc_score. NaN if one class is absent."""
    from scipy.stats import rankdata
    y = np.asarray(y, dtype=bool)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(p)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_class_ap_auc(y, p):
    ap = np.array([fast_average_precision(y[:, c], p[:, c]) for c in range(y.shape[1])])
    auc = np.array([fast_roc_auc(y[:, c], p[:, c]) for c in range(y.shape[1])])
    return ap, auc


def _equal_frequency_bins(p, bins):
    """Bin id per sample: equal-frequency by rank, but tied probabilities always share a bin."""
    sorted_p = np.sort(p)
    first_rank = np.searchsorted(sorted_p, p, side='left')
    return np.minimum(first_rank * bins // len(p), bins - 1)


def expected_calibration_error(y, p, bins=15):
    """ECE with equal-frequency bins: sum_b (n_b/N) |mean(y_b) - mean(p_b)|.

    Bins are formed by rank so each holds ~N/bins images; tied probabilities are kept
    in one bin (so a constant predictor gets a single bin and ECE = |prevalence - p|).
    """
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    ids = _equal_frequency_bins(p, bins)
    total = 0.
    for b in np.unique(ids):
        m = ids == b
        total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(p))


def reliability_curve(y, p, bins=15):
    """Equal-frequency reliability points: (mean predicted, observed frequency, count) per bin."""
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    ids = _equal_frequency_bins(p, bins)
    groups = [ids == b for b in np.unique(ids)]
    return (np.array([p[m].mean() for m in groups]), np.array([y[m].mean() for m in groups]),
            np.array([m.sum() for m in groups]))


# ---------------------------------------------------------------- bootstrap

def bootstrap_indices(n, n_boot=1000, seed=SEED):
    """Image-level resamples (with replacement). Reuse the same matrix to pair comparisons."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ap_auc(y, p, indices):
    """Per-resample per-class AP and AUC arrays of shape (n_boot, classes); NaN where undefined."""
    n_boot = len(indices)
    ap = np.full((n_boot, y.shape[1]), np.nan)
    auc = np.full((n_boot, y.shape[1]), np.nan)
    for b, idx in enumerate(indices):
        ap[b], auc[b] = per_class_ap_auc(y[idx], p[idx])
    return ap, auc


def _interval(values, alpha=.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def bootstrap_summary(y, p, indices=None, n_boot=1000, seed=SEED):
    """95% percentile CIs for macro AP, macro AUC and per-class AP.

    Macro values average the classes defined in each resample (a rare class can have
    no positives in a resample); the number of resamples where each class AP was
    undefined is reported.
    """
    if indices is None:
        indices = bootstrap_indices(len(y), n_boot, seed)
    point_ap, point_auc = per_class_ap_auc(y, p)
    ap, auc = bootstrap_ap_auc(y, p, indices)
    macro_ap = np.nanmean(ap, axis=1)
    macro_auc = np.nanmean(auc, axis=1)
    per_class = []
    for c in range(y.shape[1]):
        low, high = _interval(ap[:, c])
        per_class.append(dict(class_id=c, average_precision=float(point_ap[c]), ap_ci_low=low, ap_ci_high=high,
                              roc_auc=float(point_auc[c]), resamples_ap_undefined=int(np.isnan(ap[:, c]).sum())))
    return dict(n_boot=len(indices), macro_ap=float(np.nanmean(point_ap)), macro_ap_ci=_interval(macro_ap),
                macro_auc=float(np.nanmean(point_auc)), macro_auc_ci=_interval(macro_auc),
                per_class=per_class, _macro_ap_samples=macro_ap, _macro_auc_samples=macro_auc)


def paired_bootstrap_difference(y, p_a, p_b, indices=None, n_boot=1000, seed=SEED):
    """Bootstrap CI for macro-AP and macro-AUC difference (b - a) on the same resampled images.

    `prop_le_zero` is the share of resamples where b did not beat a (one-sided,
    p-value-style); `two_sided` doubles the smaller tail share (capped at 1).
    """
    if indices is None:
        indices = bootstrap_indices(len(y), n_boot, seed)
    out = {}
    ap_a, auc_a = bootstrap_ap_auc(y, p_a, indices)
    ap_b, auc_b = bootstrap_ap_auc(y, p_b, indices)
    pa_ap, pa_auc = per_class_ap_auc(y, p_a)
    pb_ap, pb_auc = per_class_ap_auc(y, p_b)
    for name, sa, sb, point in [('macro_ap', ap_a, ap_b, np.nanmean(pb_ap) - np.nanmean(pa_ap)),
                                ('macro_auc', auc_a, auc_b, np.nanmean(pb_auc) - np.nanmean(pa_auc))]:
        diff = np.nanmean(sb, axis=1) - np.nanmean(sa, axis=1)
        le, ge = float(np.mean(diff <= 0)), float(np.mean(diff >= 0))
        out[name] = dict(difference=float(point), ci=_interval(diff), prop_le_zero=le,
                         two_sided=float(min(1., 2 * min(le, ge))))
    return dict(n_boot=len(indices), **out)


# ---------------------------------------------------------------- timing

@contextmanager
def timer(record, key):
    """with timer(timings, 'fit'): ...  -> timings['fit'] = wall-clock seconds."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record[key] = time.perf_counter() - start


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding='utf-8')


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))
