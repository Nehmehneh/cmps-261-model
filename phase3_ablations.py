"""Phase 3: ablations for the classical baseline and the frozen-transfer classifier.

Protocol (no choice is made on tune):
  * Train on the 'fit' 80% of the train split; select hyperparameters (C, epoch) and compare variants by macro AP
    on the 20% train holdout ('select'; same stratified split, seed 7057, as the localizers).
  * Report every variant on tune: macro AP / AUC with 95% bootstrap CIs (1,000 image resamples shared by all
    variants), paired difference vs the family's reference (the current configuration), raw mean Brier,
    near-duplicate sensitivity (macro AP without the 11 tune images in cross-split pairs with r >= 0.97).
  * Cost: parameters, feature-extraction and training time on this machine, and ms/image with the Phase 7 protocol
    (same 32 tune images in memory, batch 1 and 32, 3 warm-up + 20 timed runs; peak RAM not measured here).
These tune numbers come from models trained on 80% of train; the locked final models are refitted on all of train.

Stages: classical | transfer | table   (feature caches go to data/cache/phase3/, gitignored)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import (LABEL_COLUMNS, N_CLASSES, ROOT, SEED, bootstrap_indices, bootstrap_summary, load_partitions,
                    near_duplicate_exclusions, paired_bootstrap_difference, per_class_ap_auc, verify_split, write_json)
from localization_common import selection_roles

CACHE = ROOT / 'data/cache/phase3'
OUT = ROOT / 'results/phase3'
C_GRID = [1e-4, 1e-3, 1e-2, .1]


# ======================================================================= shared

class Context:
    def __init__(self, args):
        self.args = args
        self.frame = load_partitions(args.partitions)
        self.split_check = verify_split(self.frame)
        roles = selection_roles(self.frame, 'holdout')
        self.role = self.frame.image_id.map(roles).to_numpy()
        self.y = self.frame[LABEL_COLUMNS].to_numpy()
        self.soft = self.frame[[f'vote_{c}' for c in range(N_CLASSES)]].to_numpy(float)
        self.mask = {r: self.role == r for r in ['fit', 'select', 'tune']}
        self.ids = self.frame.image_id.to_numpy(dtype=str)
        self.indices = bootstrap_indices(int(self.mask['tune'].sum()), args.n_boot, SEED)
        self.keep = ~np.isin(self.ids[self.mask['tune']], near_duplicate_exclusions('tune'))
        self.bench_ids = (ROOT / 'results/phase7/benchmark_image_ids.txt').read_text(encoding='utf-8').split()

    def macro_ap(self, part, p):
        ap, _ = per_class_ap_auc(self.y[self.mask[part]], p)
        return float(np.nanmean(ap))

    def record(self, name, family, reference, p_sel, p_tune, cost, notes='', selected=None):
        """Score a variant and write results/phase3/variants/<name>.json (+ predictions)."""
        y_t = self.y[self.mask['tune']]
        summary = bootstrap_summary(y_t, p_tune, self.indices)
        ref_path = OUT / 'predictions' / f'{reference}.npz'
        paired = None
        if name != reference and ref_path.exists():
            ref = np.load(ref_path)['p_tune']
            paired = paired_bootstrap_difference(y_t, ref, p_tune, self.indices)['macro_ap']
        ap_kept, _ = per_class_ap_auc(y_t[self.keep], p_tune[self.keep])
        row = dict(variant=name, family=family, reference=reference, selection_holdout_macro_ap=self.macro_ap('select', p_sel),
                   tune_macro_ap=summary['macro_ap'], tune_macro_ap_ci=summary['macro_ap_ci'],
                   tune_macro_auc=summary['macro_auc'], tune_macro_auc_ci=summary['macro_auc_ci'],
                   tune_mean_brier=float(((p_tune - y_t) ** 2).mean()),
                   paired_vs_reference=paired, tune_macro_ap_without_near_duplicates=float(np.nanmean(ap_kept)),
                   selected=selected or {}, notes=notes, **cost)
        (OUT / 'predictions').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / 'predictions' / f'{name}.npz', p_select=p_sel, p_tune=p_tune,
                            ids_select=self.ids[self.mask['select']], ids_tune=self.ids[self.mask['tune']])
        write_json(OUT / 'variants' / f'{name}.json', row)
        print(f"{name}: holdout {row['selection_holdout_macro_ap']:.4f} | tune {row['tune_macro_ap']:.4f} "
              f"[{row['tune_macro_ap_ci'][0]:.4f}, {row['tune_macro_ap_ci'][1]:.4f}]", flush=True)
        return row


def bench(feature_fn, output_fn, images):
    """Phase 7 timing protocol, in process: median ms/image at batch 1 and batch 32."""
    from phase7_complexity import summary_ms, timed
    single = lambda r: [images[r % len(images)]]
    full = lambda r: images
    return dict(ms_batch1=summary_ms(timed(lambda ims: output_fn(feature_fn(ims)), single), 1)['median'],
                ms_per_image_batch32=summary_ms(timed(lambda ims: output_fn(feature_fn(ims)), full), len(images))['median'])


def load_images(folder, ids):
    from PIL import Image
    out = []
    for i in ids:
        with Image.open(Path(folder) / f'{i}.png') as im:
            im.load()
            out.append(im.copy())
    return out


# ======================================================================= classical

def classical_features(image, size=128, cell=16, parts='hog_intensity'):
    """Generalised train_baseline.features_from_image (size=128, cell=16, both parts reproduces it exactly)."""
    from skimage.feature import hog
    a = np.asarray(image.convert('L').resize((size, size)), dtype=np.float32) / 255
    b = size // 8
    blocks = a.reshape(8, b, 8, b).transpose(0, 2, 1, 3).reshape(64, b * b)
    texture = np.concatenate([blocks.mean(1), blocks.std(1), np.quantile(blocks, [.1, .5, .9], axis=1).ravel()])
    if parts == 'intensity':
        return texture.astype(np.float32)
    g = hog(a, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2), block_norm='L2-Hys')
    return (g if parts == 'hog' else np.concatenate([g, texture])).astype(np.float32)


def classical_cache(ctx, name, size, cell):
    path = CACHE / f'{name}.npz'
    if path.exists():
        saved = np.load(path)
        assert np.array_equal(saved['ids'], ctx.ids)
        return saved['x'], float(saved['feature_seconds'])
    from PIL import Image
    start = time.perf_counter()
    rows = []
    for k, i in enumerate(ctx.ids):
        with Image.open(Path(ctx.args.images) / f'{i}.png') as im:
            rows.append(classical_features(im, size, cell))
        if (k + 1) % 3000 == 0:
            print(f'{name} features {k + 1}/{len(ctx.ids)}', flush=True)
    x = np.stack(rows)
    seconds = time.perf_counter() - start
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, ids=ctx.ids, feature_seconds=seconds)
    return x, seconds


def _fit_one(x, y, C, weights=None):
    from sklearn.linear_model import LogisticRegression
    if y.min() == y.max():
        return float(y.mean())
    return LogisticRegression(C=C, max_iter=1000, class_weight=None if weights is not None else 'balanced',
                              random_state=SEED).fit(x, y, sample_weight=weights)


def fit_lr(xs, y, C, soft=False, jobs=6):
    """Per-class LR on already-scaled features; soft targets via weighted positive/negative copies (Phase 2)."""
    from joblib import Parallel, delayed
    tasks = []
    n = len(xs)
    for c in range(y.shape[1]):
        if not soft:
            tasks.append((xs, (y[:, c] > .5).astype(int), None))
            continue
        v = y[:, c]
        pos, neg = np.flatnonzero(v > 0), np.flatnonzero(v < 1)
        w = np.r_[v[pos] * n / (2 * v.sum()), (1 - v[neg]) * n / (2 * (1 - v).sum())]
        tasks.append((xs[np.r_[pos, neg]], np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int), w))
    return Parallel(n_jobs=jobs)(delayed(_fit_one)(x, t, C, w) for x, t, w in tasks)


def predict_lr(models, xs):
    return np.column_stack([np.full(len(xs), m) if isinstance(m, float) else m.predict_proba(xs)[:, 1] for m in models])


def run_classical(ctx):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    base = np.load(ROOT / 'results/baseline/hog_features.npz')
    assert np.array_equal(base['ids'].astype(str), ctx.ids)
    base_x, base_seconds = base['x'], float(base['feature_seconds'])
    hog_dims = 1764
    variants = [  # name, features loader, description, transform, soft target
        ('hog16_int_128', lambda: (base_x, base_seconds), 'HOG (16 px cells) + intensity, 128 px [current]', None, False),
        ('int_128', lambda: (base_x[:, hog_dims:], base_seconds), 'intensity only, 128 px', None, False),
        ('hog16_128', lambda: (base_x[:, :hog_dims], base_seconds), 'HOG only (16 px cells), 128 px', None, False),
        ('hog8_int_128', lambda: classical_cache(ctx, 'hog8_int_128', 128, 8), 'HOG (8 px cells) + intensity, 128 px', None, False),
        ('hog16_int_256', lambda: classical_cache(ctx, 'hog16_int_256', 256, 16), 'HOG (16 px cells) + intensity, 256 px', None, False),
        ('pca256_hog16_int_128', lambda: (base_x, base_seconds), 'PCA(256) of HOG+intensity, then LR', 'pca', False),
        ('hog16_int_128_soft', lambda: (base_x, base_seconds), 'HOG+intensity 128 px, soft (vote-fraction) targets', None, True),
    ]
    feature_spec = {'hog16_int_128': (128, 16, 'hog_intensity'), 'int_128': (128, 16, 'intensity'), 'hog16_128': (128, 16, 'hog'),
                    'hog8_int_128': (128, 8, 'hog_intensity'), 'hog16_int_256': (256, 16, 'hog_intensity'),
                    'pca256_hog16_int_128': (128, 16, 'hog_intensity'), 'hog16_int_128_soft': (128, 16, 'hog_intensity')}
    images = load_images(ctx.args.images, ctx.bench_ids)
    for name, loader, description, transform, soft in variants:
        if (OUT / 'variants' / f'{name}.json').exists() and not ctx.args.force:
            print(f'{name}: done already', flush=True)
            continue
        x, feature_seconds = loader()
        fit, sel, tune = (x[ctx.mask[r]] for r in ['fit', 'select', 'tune'])
        start = time.perf_counter()
        scaler = StandardScaler().fit(fit)
        steps = [scaler]
        fs, ss, ts = scaler.transform(fit), scaler.transform(sel), scaler.transform(tune)
        if transform == 'pca':
            pca = PCA(n_components=256, random_state=SEED).fit(fs)
            steps.append(pca)
            fs, ss, ts = pca.transform(fs), pca.transform(ss), pca.transform(ts)
        target = ctx.soft[ctx.mask['fit']] if soft else ctx.y[ctx.mask['fit']]
        search = []
        for C in C_GRID:
            models = fit_lr(fs, target, C, soft=soft)
            search.append((ctx.macro_ap('select', predict_lr(models, ss)), C, models))
        best_ap, best_C, models = max(search, key=lambda s: s[0])
        train_seconds = time.perf_counter() - start
        size, cell, parts = feature_spec[name]

        def feature_fn(ims, size=size, cell=cell, parts=parts, steps=steps):
            z = np.stack([classical_features(i, size, cell, parts) for i in ims])
            for s in steps:
                z = s.transform(z)
            return z
        cost = dict(params_trainable=int(sum(m.coef_.size + m.intercept_.size for m in models if not isinstance(m, float))),
                    params_total=int(sum(m.coef_.size + m.intercept_.size for m in models if not isinstance(m, float))
                                     + (steps[-1].components_.size if transform == 'pca' else 0)),
                    feature_dims=int(x.shape[1]), feature_seconds_all_images=feature_seconds,
                    train_seconds_including_selection=train_seconds,
                    **bench(feature_fn, lambda z: predict_lr(models, z), images))
        ctx.record(name, 'classical', 'hog16_int_128', predict_lr(models, ss), predict_lr(models, ts), cost,
                   notes=description, selected=dict(C=best_C, holdout_ap_by_C={str(c): a for a, c, _ in search}))


# ======================================================================= transfer (frozen)

BACKBONES = {  # name: (constructor, weights enum name, feature dim, input size, image source)
    'mnv3s_224': ('mobilenet_v3_small', 'MobileNet_V3_Small_Weights', 576, 224, 'processed'),
    'mnv3s_320': ('mobilenet_v3_small', 'MobileNet_V3_Small_Weights', 576, 320, 'png512'),
    'mnv3l_224': ('mobilenet_v3_large', 'MobileNet_V3_Large_Weights', 960, 224, 'processed'),
    'effb0_224': ('efficientnet_b0', 'EfficientNet_B0_Weights', 1280, 224, 'processed'),
}


def build_encoder(name):
    import torchvision.models as tvm
    from torchvision import transforms
    ctor, weights_name, dim, size, source = BACKBONES[name]
    if name == 'mnv3s_224':
        # Exactly the frozen encoder of the saved transfer model (same weights as the cached features).
        bundle = torch.load(ROOT / 'results/transfer/transfer_model.pt', map_location='cpu', weights_only=True)
        net = tvm.mobilenet_v3_small(weights=None)
        encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        encoder.load_state_dict(bundle['encoder'])
    else:
        net = getattr(tvm, ctor)(weights=getattr(tvm, weights_name).DEFAULT)   # ImageNet weights (downloaded once)
        encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                    transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    return encoder.eval(), transform, source


def transfer_cache(ctx, name):
    if name == 'mnv3s_224':
        saved = np.load(ROOT / 'results/transfer/frozen_features.npz')
        assert np.array_equal(saved['ids'].astype(str), ctx.ids)
        return saved['x'], float(saved['feature_seconds'])
    path = CACHE / f'{name}.npz'
    if path.exists():
        saved = np.load(path)
        assert np.array_equal(saved['ids'], ctx.ids)
        return saved['x'], float(saved['feature_seconds'])
    from PIL import Image
    encoder, transform, source = build_encoder(name)
    folder = Path(ctx.args.images if source == 'processed' else ctx.args.png)
    start = time.perf_counter()
    rows = []
    with torch.inference_mode():
        for s in range(0, len(ctx.ids), 32):
            batch = []
            for i in ctx.ids[s:s + 32]:
                with Image.open(folder / f'{i}.png') as im:
                    batch.append(transform(im.convert('RGB')))
            rows.append(encoder(torch.stack(batch)).numpy())
            if (s // 32 + 1) % 100 == 0:
                print(f'{name} features {s + 32}/{len(ctx.ids)}', flush=True)
    x = np.concatenate(rows)
    seconds = time.perf_counter() - start
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, ids=ctx.ids, feature_seconds=seconds)
    return x, seconds


def make_head(dim, hidden):
    if hidden:
        return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(.3), nn.Linear(hidden, N_CLASSES))
    return nn.Linear(dim, N_CLASSES)


def train_head(ctx, x, target, hidden=None, epochs=40, weight_decay=.1):
    """Same recipe as train_transfer.py; the epoch is chosen by holdout macro AP (not tune)."""
    fit, sel = x[ctx.mask['fit']], x[ctx.mask['select']]
    mean, std = fit.mean(0), fit.std(0).clip(.01)
    xt, xs = torch.from_numpy((fit - mean) / std), torch.from_numpy((sel - mean) / std)
    yt = torch.from_numpy(target.astype(np.float32))
    pos = yt.sum(0)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=((len(yt) - pos) / pos.clamp(min=1)).sqrt().clamp(max=20))
    torch.manual_seed(SEED)
    head = make_head(x.shape[1], hidden)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=weight_decay)
    best, history = (-1, None, 0), []
    for epoch in range(epochs):
        head.train()
        for rows in torch.randperm(len(xt)).split(128):
            optimizer.zero_grad()
            loss_function(head(xt[rows]), yt[rows]).backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            ap = ctx.macro_ap('select', torch.sigmoid(head(xs)).numpy())
        history.append(ap)
        if ap > best[0]:
            best = (ap, {k: v.clone() for k, v in head.state_dict().items()}, epoch + 1)
    head.load_state_dict(best[1])
    head.eval()
    return head, mean, std, best[2], history


def run_transfer(ctx):
    variants = [  # name, backbone, hidden, soft, description
        ('mnv3s_224_linear', 'mnv3s_224', None, False, 'frozen MobileNetV3-Small 224 px, linear head [current]'),
        ('mnv3s_224_mlp256', 'mnv3s_224', 256, False, 'frozen MobileNetV3-Small 224 px, 256-unit hidden layer + dropout 0.3'),
        ('mnv3s_320_linear', 'mnv3s_320', None, False, 'frozen MobileNetV3-Small 320 px (from the 512 px PNGs), linear head'),
        ('mnv3l_224_linear', 'mnv3l_224', None, False, 'frozen MobileNetV3-Large 224 px, linear head'),
        ('effb0_224_linear', 'effb0_224', None, False, 'frozen EfficientNet-B0 224 px, linear head'),
        ('mnv3s_224_linear_soft', 'mnv3s_224', None, True, 'frozen MobileNetV3-Small 224 px, linear head, soft targets'),
    ]
    torch.set_num_threads(8)
    for name, backbone, hidden, soft, description in variants:
        if (OUT / 'variants' / f'{name}.json').exists() and not ctx.args.force:
            print(f'{name}: done already', flush=True)
            continue
        if ctx.args.only and backbone not in ctx.args.only:
            continue
        x, feature_seconds = transfer_cache(ctx, backbone)
        start = time.perf_counter()
        target = ctx.soft[ctx.mask['fit']] if soft else ctx.y[ctx.mask['fit']]
        head, mean, std, epoch, history = train_head(ctx, x, target, hidden)
        train_seconds = time.perf_counter() - start
        mt, st = torch.from_numpy(mean), torch.from_numpy(std)
        with torch.inference_mode():
            score = lambda part: torch.sigmoid(head((torch.from_numpy(x[ctx.mask[part]]) - mt) / st)).numpy()
            p_sel, p_tune = score('select'), score('tune')
        encoder, transform, source = build_encoder(backbone)
        images = load_images(ctx.args.images if source == 'processed' else ctx.args.png, ctx.bench_ids)

        def feature_fn(ims):
            with torch.inference_mode():
                return encoder(torch.stack([transform(i.convert('RGB')) for i in ims]))

        def output_fn(z):
            with torch.inference_mode():
                return torch.sigmoid(head((z - mt) / st)).numpy()
        frozen = sum(p.numel() for p in encoder.parameters())
        trainable = sum(p.numel() for p in head.parameters())
        cost = dict(params_trainable=int(trainable), params_total=int(frozen + trainable), feature_dims=int(x.shape[1]),
                    feature_seconds_all_images=feature_seconds, train_seconds_including_selection=train_seconds,
                    **bench(feature_fn, output_fn, images))
        ctx.record(name, 'transfer', 'mnv3s_224_linear', p_sel, p_tune, cost, notes=description,
                   selected=dict(epoch=epoch, holdout_ap_by_epoch=history))


# ======================================================================= table

def run_table(ctx):
    rows = []
    for path in sorted((OUT / 'variants').glob('*.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        p = r.get('paired_vs_reference') or {}
        rows.append(dict(family=r['family'], variant=r['variant'], description=r['notes'],
                         selected=json.dumps({k: v for k, v in r['selected'].items() if not k.startswith('holdout_ap_by')}),
                         holdout_macro_ap=r['selection_holdout_macro_ap'], tune_macro_ap=r['tune_macro_ap'],
                         tune_macro_ap_ci_low=r['tune_macro_ap_ci'][0], tune_macro_ap_ci_high=r['tune_macro_ap_ci'][1],
                         tune_macro_auc=r['tune_macro_auc'], tune_mean_brier=r['tune_mean_brier'],
                         diff_vs_reference=p.get('difference'), diff_ci_low=(p.get('ci') or [None, None])[0],
                         diff_ci_high=(p.get('ci') or [None, None])[1], diff_share_le_zero=p.get('prop_le_zero'),
                         tune_macro_ap_without_near_duplicates=r['tune_macro_ap_without_near_duplicates'],
                         params_total=r['params_total'], params_trainable=r['params_trainable'],
                         feature_seconds_all_images=r['feature_seconds_all_images'],
                         train_seconds=r['train_seconds_including_selection'], ms_batch1=r['ms_batch1'],
                         ms_per_image_batch32=r['ms_per_image_batch32']))
    table = pd.DataFrame(rows)
    table['holdout_rank_in_family'] = table.groupby('family').holdout_macro_ap.rank(ascending=False).astype(int)
    table.sort_values(['family', 'holdout_rank_in_family']).to_csv(OUT / 'ablation_table.csv', index=False)
    print(table.sort_values(['family', 'holdout_rank_in_family'])[['family', 'variant', 'holdout_macro_ap', 'tune_macro_ap',
                                                                   'diff_vs_reference', 'ms_batch1']].round(4).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['classical', 'transfer', 'table'])
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--only', nargs='*', help='transfer: restrict to these backbones')
    parser.add_argument('--force', action='store_true', help='recompute variants that already have results')
    args = parser.parse_args()
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = Context(args)
    {'classical': run_classical, 'transfer': run_transfer, 'table': run_table}[args.stage](ctx)
    write_json(OUT / f'{args.stage}_run.json', dict(split_check=ctx.split_check, roles={r: int(m.sum()) for r, m in ctx.mask.items()},
                                                     wall_clock_seconds=time.perf_counter() - started))


if __name__ == '__main__':
    main()
