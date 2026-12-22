"""Phase 7: complexity trade-off table — same CPU, same images, same timing protocol for all four models.

Models: baseline (HOG + intensity LR), transfer (frozen MobileNetV3-Small + linear head),
level1 (patch HOG localizer), level2 (feature-map localizer).
Protocol:
  * The same 32 tune images (seeded choice) for every model, decoded into memory beforehand, so disk
    I/O is excluded; each model's own preprocessing (resize, grayscale, normalisation) is included.
  * Each model runs in a fresh subprocess, so its peak RAM (peak working set) is its own.
  * Batch 1: 3 warm-up + 20 timed runs (run r uses image r mod 32). Batch 32: 3 warm-up + 20 timed runs
    over all 32 images; per-image time = run time / 32. Median and IQR are reported.
  * "Feature" time is the feature stage alone (HOG / encoder / patch features); "inference" is the
    full path to the output (probabilities, or decoded boxes for the localizers).
  * The same torch thread count for every model (--threads); sklearn/numpy use their default BLAS threads.
Training times come only from records made on THIS machine (Phase 1 OOF run, Phase 4 summaries);
anything not measured here is left blank and labelled, never copied from the old machine.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, SEED, load_partitions, verify_split, write_json

MODELS = ['baseline', 'transfer', 'finetuned', 'level1', 'level2']
WARMUP, TIMED, BATCH = 3, 20, 32


# ======================================================================= worker side

def peak_ram_mb():
    import psutil
    info = psutil.Process().memory_info()
    return (getattr(info, 'peak_wset', None) or info.rss) / 2 ** 20


def build(model, args):
    """Returns (feature_fn(images) -> features, head_fn(features) -> output, parameter counts)."""
    import torch
    from PIL import Image  # noqa: F401
    if model == 'finetuned':
        # Locked classifier L2: MobileNetV3-Small 224 px with the last 3 blocks fine-tuned (Phase 3).
        from torch import nn
        from phase3_finetune import EVAL_TF, Model
        saved = torch.load(args.finetuned_model, map_location='cpu', weights_only=True)
        net = Model(saved['unfreeze'])
        net.load_state_dict(saved['state'])
        net.eval()

        def features(ims):
            with torch.inference_mode():
                batch = torch.stack([EVAL_TF(i.convert('RGB')) for i in ims])
                return torch.flatten(nn.functional.adaptive_avg_pool2d(net.features(batch), 1), 1)

        def output(x):
            with torch.inference_mode():
                return torch.sigmoid(net.head(x)).numpy()
        return features, output, dict(total=int(sum(p.numel() for p in net.parameters())),
                                      trainable=int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
                                      fitted_statistics=0), [args.finetuned_model]
    if model == 'baseline':
        import joblib
        from train_baseline import features_from_image, predict
        bundle = joblib.load(args.baseline_model)   # project's own model file (trusted)
        models = bundle['models']
        trainable = sum(m[-1].coef_.size + m[-1].intercept_.size for m in models if not isinstance(m, float))
        stats = sum(m[0].mean_.size + m[0].scale_.size for m in models if not isinstance(m, float))
        return (lambda ims: np.stack([features_from_image(i, 'hog_intensity') for i in ims]),
                lambda x: predict(models, x), dict(total=trainable, trainable=trainable, fitted_statistics=stats),
                [args.baseline_model])
    if model in ('transfer', 'level2'):
        from torch import nn
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small
        bundle = torch.load(args.transfer_model, map_location='cpu', weights_only=True)
        backbone = mobilenet_v3_small(weights=None)
        encoder = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        encoder.load_state_dict(bundle['encoder'])
        encoder.eval()
        frozen = sum(p.numel() for p in encoder.parameters())
        size = 224 if model == 'transfer' else 512
        transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                        transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
        if model == 'transfer':
            head = nn.Linear(576, 14)
            head.load_state_dict(bundle['head'])
            head.eval()
            mean, std = bundle['feature_mean'], bundle['feature_std']

            def features(ims):
                with torch.inference_mode():
                    return encoder(torch.stack([transform(i.convert('RGB')) for i in ims]))

            def output(x):
                with torch.inference_mode():
                    return torch.sigmoid(head((x - mean) / std)).numpy()
            trainable = sum(p.numel() for p in head.parameters())
            return features, output, dict(total=frozen + trainable, trainable=trainable,
                                          fitted_statistics=int(mean.numel() + std.numel())), [args.transfer_model]
        from localization_common import decode_grid
        from localize_featuremap import cell_geometry
        saved = torch.load(args.level2_head, map_location='cpu', weights_only=True)
        head = nn.Conv2d(576, 14, kernel_size=1)
        head.load_state_dict(saved['head'])
        head.eval()
        mean = saved['feature_mean'].reshape(1, -1, 1, 1)
        std = saved['feature_std'].reshape(1, -1, 1, 1)
        thresholds = [np.inf if t is None else t for t in saved['thresholds']['heatmap']]
        conv = encoder[0]

        def features(ims):
            with torch.inference_mode():
                return conv(torch.stack([transform(i.convert('RGB')) for i in ims])), [i.size for i in ims]

        def output(x):
            maps, sizes = x
            with torch.inference_mode():
                grids = torch.sigmoid(head((maps - mean) / std)).numpy()
            boxes = []
            for grid, size in zip(grids, sizes):
                _, (xe, ye) = cell_geometry(*size)
                boxes.append([decode_grid(grid[c], xe, ye, thresholds[c]) for c in range(14)])
            return boxes
        trainable = sum(p.numel() for p in head.parameters())
        return features, output, dict(total=frozen + trainable, trainable=trainable,
                                      fitted_statistics=int(mean.numel() + std.numel())), [args.level2_head, args.transfer_model]
    if model == 'level1':
        import joblib
        from localization_common import decode_grid
        from localize_patches import patch_features, patches_to_cells, score
        bundle = joblib.load(args.level1_model)    # project's own model file (trusted)
        thresholds = [np.inf if t is None else t for t in bundle['thresholds']['heatmap']]
        models, scaler = bundle['models'], bundle['scaler']

        def features(ims):
            return [patch_features(np.asarray(i.convert('L'), dtype=np.float32) / 255) for i in ims]

        def output(items):
            stacked = np.concatenate([f for f, _, _, _ in items])
            p = score(models, scaler.transform(stacked))
            out, start = [], 0
            for f, _, shape, (xe, ye) in items:
                grid = patches_to_cells(p[start:start + len(f)], shape)
                start += len(f)
                out.append([decode_grid(grid[c], xe, ye, thresholds[c]) for c in range(14)])
            return out
        trainable = sum(m.coef_.size + m.intercept_.size for m in models if not isinstance(m, float))
        return features, output, dict(total=trainable, trainable=trainable,
                                      fitted_statistics=int(scaler.mean_.size + scaler.scale_.size)), [args.level1_model]
    raise ValueError(model)


def timed(fn, inputs_for_run):
    for r in range(WARMUP):
        fn(inputs_for_run(r))
    out = []
    for r in range(TIMED):
        data = inputs_for_run(r)
        t0 = time.perf_counter()
        fn(data)
        out.append(time.perf_counter() - t0)
    return np.array(out)


def summary_ms(seconds, per):
    ms = seconds * 1000 / per
    return dict(median=float(np.median(ms)), q25=float(np.quantile(ms, .25)), q75=float(np.quantile(ms, .75)))


def worker(args):
    import torch
    from PIL import Image
    torch.set_num_threads(args.threads)
    ram_start = peak_ram_mb()
    ids = Path(args.bench_ids).read_text(encoding='utf-8').split()
    folder = args.png if args.worker in ('level1', 'level2') else args.images
    images = []
    for i in ids:
        with Image.open(Path(folder) / f'{i}.png') as opened:
            opened.load()
            images.append(opened.copy())
    features, output, params, files = build(args.worker, args)
    ram_loaded = peak_ram_mb()
    single = lambda r: [images[r % len(images)]]
    full = lambda r: images
    result = dict(model=args.worker, images=len(images), input_folder=str(folder), threads=args.threads,
                  feature_ms_batch1=summary_ms(timed(features, single), 1),
                  feature_ms_per_image_batch32=summary_ms(timed(features, full), len(images)),
                  inference_ms_batch1=summary_ms(timed(lambda ims: output(features(ims)), single), 1),
                  inference_ms_per_image_batch32=summary_ms(timed(lambda ims: output(features(ims)), full), len(images)),
                  parameters=params, files=[str(f) for f in files],
                  size_on_disk_bytes=int(sum(Path(f).stat().st_size for f in files)),
                  ram_mb=dict(after_imports=ram_start, after_model_load=ram_loaded, peak=peak_ram_mb()))
    print(json.dumps(result))


# ======================================================================= orchestrator side

def power_state():
    """Battery / mains state (timings on a throttled laptop are not comparable to mains-power runs)."""
    import psutil
    battery = psutil.sensors_battery()
    if battery is None:
        return dict(power_plugged=None, note='no battery reported (desktop or unavailable)')
    return dict(power_plugged=bool(battery.power_plugged), battery_percent=float(battery.percent))


def frozen_cache_seconds(path):
    """Encoder extraction time recorded inside the frozen-feature cache when it was built."""
    path = Path(path)
    if not path.exists():
        return None
    saved = np.load(path)
    return float(saved['feature_seconds']) if 'feature_seconds' in saved.files else None


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def training_records(args):
    """Training times measured on this machine, with their source file; None where not measured here."""
    oof = read_json(args.oof_run)
    repro = read_json(args.reproduction)
    l1, l2 = read_json(args.level1_summary), read_json(args.level2_summary)
    timings = (repro or {}).get('timings', {})
    rows = dict(
        baseline=dict(train_features_seconds=None if timings.get('hog_features_from_cache', True) else timings.get('hog_feature_seconds'),
                      train_fit_seconds=(oof or {}).get('baseline', {}).get('timings', {}).get('full_refit_seconds'),
                      train_source='phase1 oof_run.json (full-train refit); HOG time only if the cache was built on this machine'),
        transfer=dict(train_features_seconds=frozen_cache_seconds(args.frozen_cache),
                      train_fit_seconds=(oof or {}).get('transfer', {}).get('timings', {}).get('full_refit_seconds'),
                      train_source='phase1 oof_run.json (full-train refit); encoder time = feature_seconds stored in '
                                   'frozen_features.npz (rebuilt on this machine 13 Nov 2026, train+tune images)'),
        level1=dict(train_features_seconds=(l1 or {}).get('train_seconds', {}).get('features_fit_images'),
                    train_fit_seconds=None if l1 is None else l1['train_seconds']['c_search'] + l1['train_seconds']['final_fit'],
                    train_source='phase4 level1 summary.json (C search + final fit). Feature time is the SUM of per-image '
                                 'extraction time over 6 parallel processes (work time, not wall-clock time)'),
        level2=dict(train_features_seconds=(l2 or {}).get('train_seconds', {}).get('feature_map_extraction_all_images'),
                    train_fit_seconds=(l2 or {}).get('train_seconds', {}).get('head_training'),
                    train_source='phase4 level2 summary.json (head training; map extraction if not cached)'))
    ft = read_json(args.finetuned_record)
    rows['finetuned'] = dict(train_features_seconds=None,
                             train_fit_seconds=(ft or {}).get('train_seconds_including_selection'),
                             train_source='phase3 variants/mnv3s_224_ft3.json: fine-tuning incl. holdout evaluation per epoch '
                                          '(16 epochs on the fit 80%; includes a ~15-min external stall in epoch 8); '
                                          'no feature cache (images augmented on the fly)')
    return rows


def main_metric(args):
    boot = read_json(args.phase1_bootstrap)
    out = {}
    for m in ['baseline', 'transfer']:
        s = (boot or {}).get('intervals', {}).get(f'{m}/raw')
        out[m] = dict(metric='macro AP (tune, raw)', value=s['macro_ap'], ci=s['macro_ap_ci']) if s else None
    for m, path in [('level1', args.level1_summary), ('level2', args.level2_summary)]:
        s = read_json(path)
        r = (s or {}).get('results', {}).get('heatmap', {}).get('iou_0.4')
        out[m] = dict(metric='mAP@0.4 (tune, heatmap)', value=r['mAP'], ci=r['mAP_ci']) if r else None
    locked = (read_json(args.locked_summary) or {}).get('classifiers', {}).get('classifier_l2')
    out['finetuned'] = dict(metric='macro AP (tune, raw; trained on 80% of train)', value=locked['macro_ap'],
                            ci=locked['macro_ap_ci']) if locked else None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=MODELS)
    parser.add_argument('--bench-ids')
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--baseline-model', default=str(ROOT / 'results/baseline/classical_baseline.joblib'))
    parser.add_argument('--transfer-model', default=str(ROOT / 'results/transfer/transfer_model.pt'))
    parser.add_argument('--level1-model', default=str(ROOT / 'results/phase4/level1/patch_model.joblib'))
    parser.add_argument('--level2-head', default=str(ROOT / 'results/phase4/level2/featuremap_head.pt'))
    parser.add_argument('--finetuned-model', default=str(ROOT / 'results/phase3/mnv3s_224_ft3.pt'))
    parser.add_argument('--finetuned-record', default=str(ROOT / 'results/phase3/variants/mnv3s_224_ft3.json'))
    parser.add_argument('--locked-summary', default=str(ROOT / 'results/locked/locked_tune_summary.json'))
    parser.add_argument('--level1-summary', default=str(ROOT / 'results/phase4/level1/summary.json'))
    parser.add_argument('--level2-summary', default=str(ROOT / 'results/phase4/level2/summary.json'))
    parser.add_argument('--oof-run', default=str(ROOT / 'results/phase1/oof_run.json'))
    parser.add_argument('--reproduction', default=str(ROOT / 'results/phase0/reproduction_check.json'))
    parser.add_argument('--phase1-bootstrap', default=str(ROOT / 'results/phase1/bootstrap.json'))
    parser.add_argument('--frozen-cache', default=str(ROOT / 'results/transfer/frozen_features.npz'))
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--output', default='results/phase7')
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    args = parser.parse_args()
    if args.worker:
        return worker(args)

    started = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    power_start = power_state()
    if power_start.get('power_plugged') is False:
        print('WARNING: running on battery. Laptop CPUs throttle on battery (HOG was ~3x slower in testing); '
              'plug in before measuring timings for the report.', flush=True)
    frame = load_partitions(args.partitions)
    split_check = 'skipped (synthetic test)' if args.skip_split_check else verify_split(frame)
    tune = frame.image_id[frame.split.eq('tune')].to_numpy()
    ids = sorted(np.random.default_rng(SEED).choice(tune, min(BATCH, len(tune)), replace=False))
    (out / 'benchmark_image_ids.txt').write_text('\n'.join(ids), encoding='utf-8')

    passthrough = ['--images', args.images, '--png', args.png, '--baseline-model', args.baseline_model,
                   '--transfer-model', args.transfer_model, '--level1-model', args.level1_model,
                   '--level2-head', args.level2_head, '--finetuned-model', args.finetuned_model, '--threads', str(args.threads),
                   '--bench-ids', str(out / 'benchmark_image_ids.txt')]
    measured, problems = {}, {}
    for model in args.models:
        done = subprocess.run([sys.executable, __file__, '--worker', model, *passthrough], capture_output=True, text=True,
                              env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
        if done.returncode:
            problems[model] = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else f'exit {done.returncode}'
            print(f'{model}: FAILED: {problems[model]}', flush=True)
            continue
        measured[model] = json.loads(done.stdout.strip().splitlines()[-1])
        print(f"{model}: {measured[model]['inference_ms_batch1']['median']:.1f} ms/image (batch 1)", flush=True)

    train, metric = training_records(args), main_metric(args)
    rows = []
    for model in args.models:
        m = measured.get(model)
        if m is None:
            rows.append(dict(model=model, status=f'not measured: {problems.get(model)}'))
            continue
        q = metric.get(model)
        rows.append(dict(model=model, status='measured', params_total=m['parameters']['total'],
                         params_trainable=m['parameters']['trainable'], fitted_statistics=m['parameters']['fitted_statistics'],
                         size_on_disk_mb=m['size_on_disk_bytes'] / 2 ** 20,
                         feature_ms_batch1=m['feature_ms_batch1']['median'],
                         feature_ms_per_image_batch32=m['feature_ms_per_image_batch32']['median'],
                         inference_ms_batch1=m['inference_ms_batch1']['median'],
                         inference_ms_batch1_iqr=f"{m['inference_ms_batch1']['q25']:.1f}-{m['inference_ms_batch1']['q75']:.1f}",
                         inference_ms_per_image_batch32=m['inference_ms_per_image_batch32']['median'],
                         peak_ram_mb=m['ram_mb']['peak'], ram_mb_model_increment=m['ram_mb']['peak'] - m['ram_mb']['after_imports'],
                         **train[model],
                         main_metric=None if q is None else q['metric'], main_metric_value=None if q is None else q['value'],
                         main_metric_ci_low=None if q is None or q['ci'] is None else q['ci'][0],
                         main_metric_ci_high=None if q is None or q['ci'] is None else q['ci'][1]))
    pd.DataFrame(rows).to_csv(out / 'complexity.csv', index=False)
    import platform
    power_end = power_state()
    write_json(out / 'complexity.json', dict(split_check=split_check, protocol=__doc__, cpu=platform.processor(),
                                             power_start=power_start, power_end=power_end,
                                             timings_on_mains_power=bool(power_start.get('power_plugged', True)
                                                                         and power_end.get('power_plugged', True)),
                                             logical_cpus=os.cpu_count(), torch_threads=args.threads,
                                             benchmark_images=ids, measurements=measured, failures=problems,
                                             wall_clock_seconds=time.perf_counter() - started))
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
