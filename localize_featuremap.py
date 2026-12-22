"""Phase 4, Level 2: frozen MobileNetV3-Small feature map + 1x1-conv per-class head.

Input: each 512px original-ratio PNG resized (squashed) to 512x512, 3 channels, ImageNet normalization,
the same convention as the classification model (full radiograph, no crop). The encoder is the one
saved in results/transfer/transfer_model.pt (frozen). Output: a 576 x 16 x 16 feature map; each
cell covers 1/16 of the PNG's width and height.
Cell label rule (same as Level 1): a majority consensus box covers > 30% of the cell, or contains the box centre.
Head: a 1x1 convolution (576 -> 14, i.e. a per-cell linear layer), weighted BCE with the classification
model's pos_weight rule, AdamW (lr 0.003, weight decay 0.1); the epoch is chosen by cell-level macro AP
on the selection images. Training rows: positive cells (capped per image) + random negative cells.
Decoding, threshold selection, variants and evaluation: same as Level 1 (localization_common.py).
Feature maps are cached (float16 memmap) in data/cache/, which is gitignored.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from common import near_duplicate_exclusions, N_CLASSES, ROOT, SEED, fast_average_precision, write_json
from localization_common import (near_duplicate_map, save_grids, Stopwatch, apply_image_probability, boxes_by_image, decode_all, evaluate,
                                 load_inputs, require_image_probabilities, rect_labels, sample_rows,
                                 select_thresholds, selection_ids)

INPUT, GRID, CHANNELS = 512, 16, 576


def build_encoder(model_path):
    from torchvision.models import mobilenet_v3_small
    bundle = torch.load(model_path, map_location='cpu', weights_only=True)
    backbone = mobilenet_v3_small(weights=None)
    encoder = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    encoder.load_state_dict(bundle['encoder'])
    # Keep the spatial map: drop pooling and flattening.
    return encoder[0].eval(), sum(p.numel() for p in encoder.parameters())


def load_tensor(path):
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize((INPUT, INPUT)), transforms.ToTensor(),
                                    transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    with Image.open(path) as image:
        size = image.size
        return transform(image.convert('RGB')), size


def feature_maps(ids, lookup, encoder, cache_dir, batch_size, watch):
    """float16 memmap (N, 576, 16, 16) and PNG sizes (N, 2), cached under cache_dir and checked by IDs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    maps_path, ids_path, sizes_path = (cache_dir / 'featuremap512.npy', cache_dir / 'featuremap512_ids.npy',
                                       cache_dir / 'featuremap512_sizes.npy')
    if maps_path.exists() and ids_path.exists() and sizes_path.exists():
        if np.array_equal(np.load(ids_path), np.asarray(ids, dtype=str)):
            return np.load(maps_path, mmap_mode='r'), np.load(sizes_path), True
        raise ValueError(f'{maps_path} was built for different image IDs; move it aside to rebuild')
    maps = np.lib.format.open_memmap(maps_path.with_suffix('.partial.npy'), mode='w+', dtype=np.float16,
                                     shape=(len(ids), CHANNELS, GRID, GRID))
    sizes = np.zeros((len(ids), 2), dtype=np.int32)
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            chunk = ids[start:start + batch_size]
            with watch('feature_map_extraction'):
                loaded = [load_tensor(lookup[i]) for i in chunk]
                batch = torch.stack([t for t, _ in loaded])
                maps[start:start + len(chunk)] = encoder(batch).numpy().astype(np.float16)
            sizes[start:start + len(chunk)] = [s for _, s in loaded]
            if (start // batch_size + 1) % 25 == 0:
                print(f'feature maps {start + len(chunk)}/{len(ids)}', flush=True)
    maps.flush()
    del maps
    maps_path.with_suffix('.partial.npy').replace(maps_path)
    np.save(ids_path, np.asarray(ids, dtype=str))
    np.save(sizes_path, sizes)
    return np.load(maps_path, mmap_mode='r'), sizes, False


def cell_geometry(width, height):
    x_edges = np.linspace(0, width, GRID + 1)
    y_edges = np.linspace(0, height, GRID + 1)
    gx, gy = np.meshgrid(np.arange(GRID), np.arange(GRID))      # row-major: cell index = row * 16 + col
    rects = np.column_stack([x_edges[gx.ravel()], y_edges[gy.ravel()], x_edges[gx.ravel() + 1], y_edges[gy.ravel() + 1]])
    return rects, (x_edges, y_edges)


def cells(maps, k):
    return np.asarray(maps[k], dtype=np.float32).reshape(CHANNELS, GRID * GRID).T     # (256, 576)


def macro_ap(y, p):
    values = [fast_average_precision(y[:, c], p[:, c]) for c in range(N_CLASSES) if y[:, c].any()]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes', default='data/processed/boxes/majority_boxes.csv')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--model', default=str(ROOT / 'results/transfer/transfer_model.pt'))
    parser.add_argument('--cache-dir', default='data/cache')
    parser.add_argument('--output', default='results/phase4/level2')
    parser.add_argument('--selection-split', choices=['holdout', 'tune'], default='holdout')
    parser.add_argument('--holdout-fraction', type=float, default=.2)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--weight-decay', type=float, default=.1)
    parser.add_argument('--max-positive-per-image', type=int, default=64)
    parser.add_argument('--negatives-per-image', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--latency-images', type=int, default=50)
    parser.add_argument('--image-probs', nargs='+',
                        default=['results/phase1/oof_transfer.npz', 'results/transfer/tuning_predictions.npz'])
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--skip-split-check', action='store_true', help='synthetic tests only')
    parser.add_argument('--save-grids', default=None,
                        help='also save raw select+tune heatmaps to this .npz (for the Phase 5 decoder comparison)')
    parser.add_argument('--split-seed', type=int, default=None,
                        help='Phase 6: re-split train+tune with this seed (7057 = original split)')
    parser.add_argument('--no-image-prob-variant', action='store_true',
                        help='Phase 6 re-splits only: no matching OOF probabilities exist, run the heatmap variant alone')
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    watch = Stopwatch()

    frame, roles, boxes, lookup, split_check = load_inputs(args)
    truth_by_image = boxes_by_image(boxes)
    ids = frame.image_id.tolist()
    # Stop early (before feature extraction) if the image-probability variant cannot run.
    probability = None if args.no_image_prob_variant else require_image_probabilities(
        args.image_probs, [i for i in ids if roles[i] != 'fit'])
    encoder, encoder_parameters = build_encoder(args.model)
    maps, sizes, from_cache = feature_maps(ids, lookup, encoder, Path(args.cache_dir), args.batch_size, watch)

    train_x, train_y, held = [], [], {}
    geometry = {}
    for k, image_id in enumerate(ids):
        rects, edges = cell_geometry(*sizes[k])
        geometry[image_id] = edges
        labels = rect_labels(rects, *truth_by_image.get(image_id, (np.zeros(0, int), np.zeros((0, 4)))))
        if roles[image_id] == 'fit':
            rows = sample_rows(labels, np.random.default_rng([SEED, k]), args.max_positive_per_image,
                               args.negatives_per_image)
            train_x.append(cells(maps, k)[rows]); train_y.append(labels[rows])
        else:
            held[image_id] = (k, labels)
    x = np.concatenate(train_x); y = np.concatenate(train_y).astype(np.float32)
    del train_x, train_y
    mean, std = x.mean(0), x.std(0).clip(.01)
    xt, yt = torch.from_numpy((x - mean) / std), torch.from_numpy(y)
    pos = yt.sum(0)
    pos_weight = ((len(yt) - pos) / pos.clamp(min=1)).sqrt().clamp(max=20)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    select = selection_ids(roles.loc[ids], args.selection_split)
    sel_x = torch.from_numpy(np.concatenate([(cells(maps, held[i][0]) - mean) / std for i in select]))
    sel_y = np.concatenate([held[i][1] for i in select])

    torch.manual_seed(SEED)
    head = nn.Conv2d(CHANNELS, N_CLASSES, kernel_size=1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=args.weight_decay)
    history, best = [], (-1., None, 0)

    def per_cell(features):   # (n, 576) -> (n, 14) logits through the 1x1 conv
        return head(features[:, :, None, None])[:, :, 0, 0]

    with watch('head_training'):
        for epoch in range(args.epochs):
            head.train()
            losses = []
            for rows in torch.randperm(len(xt)).split(1024):
                optimizer.zero_grad()
                loss = loss_function(per_cell(xt[rows]), yt[rows])
                loss.backward(); optimizer.step(); losses.append(loss.item())
            head.eval()
            with torch.inference_mode():
                p = torch.sigmoid(torch.cat([per_cell(b) for b in sel_x.split(65536)])).numpy()
            score = macro_ap(sel_y, p)
            history.append(dict(epoch=epoch + 1, training_loss=float(np.mean(losses)), selection_cell_macro_ap=score))
            if score is not None and score > best[0]:
                best = (score, {k: v.clone() for k, v in head.state_dict().items()}, epoch + 1)
    head.load_state_dict(best[1])
    head.eval()
    pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
    del sel_x, xt

    grids = {}
    with torch.inference_mode():
        for image_id, (k, _) in held.items():
            with watch(f'head_scoring_{roles[image_id]}'):
                logits = per_cell(torch.from_numpy((cells(maps, k) - mean) / std))
                grids[image_id] = torch.sigmoid(logits).numpy().T.reshape(N_CLASSES, GRID, GRID)
    tune_ids = [i for i in ids if roles[i] == 'tune']
    report = dict(split_check=split_check, split_seed=args.split_seed, selection_split=args.selection_split,
                  leaky_selection=args.selection_split == 'tune', feature_maps_from_cache=from_cache,
                  images=roles.loc[ids].value_counts().to_dict(), training_rows=int(len(x)),
                  training_positive_rows_by_class=y.sum(0).astype(int).tolist(), best_epoch=best[2],
                  selection_cell_macro_ap=best[0],
                  tune_cell_macro_ap=macro_ap(np.concatenate([held[i][1] for i in tune_ids]),
                                              np.concatenate([grids[i].reshape(N_CLASSES, -1).T for i in tune_ids])))
    disabled = [c for c in range(N_CLASSES) if y[:, c].sum() == 0]

    if args.save_grids:
        save_grids(args.save_grids, grids, geometry, roles)
    variants = {'heatmap': grids}
    if probability is not None:
        variants['heatmap_x_image_prob'] = apply_image_probability(grids, probability)
    per_class, threshold_tables, summary = [], [], {}
    for name, variant in variants.items():
        with watch(f'threshold_selection_{name}'):
            thresholds, table = select_thresholds(variant, geometry, boxes, select, disabled=disabled)
        threshold_tables.append(table.assign(variant=name))
        with watch(f'decoding_tune_{name}'):
            predictions = decode_all(variant, geometry, thresholds, tune_ids)
        predictions.to_csv(out / f'tune_predictions_{name}.csv', index=False)
        table, s = evaluate(predictions, boxes, tune_ids, n_boot=args.n_boot, label=name)
        if args.split_seed is None:   # the audit's split labels only apply to the original split
            s['near_duplicate_sensitivity'] = near_duplicate_map(predictions, boxes, tune_ids,
                                                                 near_duplicate_exclusions('tune'))
        per_class.append(table)
        summary[name] = dict(**s, thresholds=[None if not np.isfinite(t) else float(t) for t in thresholds],
                             tune_predicted_boxes=int(len(predictions)))
    pd.concat(per_class).to_csv(out / 'per_class.csv', index=False)
    pd.concat(threshold_tables).to_csv(out / 'threshold_selection.csv', index=False)

    head_path = out / 'featuremap_head.pt'
    torch.save(dict(head=head.state_dict(), feature_mean=torch.from_numpy(mean), feature_std=torch.from_numpy(std),
                    thresholds={k: v['thresholds'] for k, v in summary.items()}, input=INPUT, grid=GRID,
                    encoder_source=str(args.model)), head_path)

    # Per-image latency on a sample of tune images, batch size 1, end to end from the PNG file.
    latency = []
    latency_thresholds = np.array([np.inf if t is None else t for t in summary['heatmap']['thresholds']])
    with torch.inference_mode():
        for image_id in tune_ids[:args.latency_images]:
            t0 = time.perf_counter()
            tensor, size = load_tensor(lookup[image_id])
            fmap = encoder(tensor[None]).numpy()[0].reshape(CHANNELS, -1).T
            grid = torch.sigmoid(per_cell(torch.from_numpy((fmap - mean) / std))).numpy().T.reshape(N_CLASSES, GRID, GRID)
            _, edges = cell_geometry(*size)
            decode_all({image_id: grid}, {image_id: edges}, latency_thresholds, [image_id])
            latency.append(time.perf_counter() - t0)
    report.update(results=summary, epochs_run=args.epochs,
                  inference_ms_per_image=dict(end_to_end_batch1_median=float(np.median(latency) * 1000) if latency else None,
                                              images_timed=len(latency), threads=args.threads),
                  train_seconds=dict(feature_map_extraction_all_images=watch.seconds.get('feature_map_extraction'),
                                     head_training=watch.seconds.get('head_training')),
                  head_parameters=int(sum(p.numel() for p in head.parameters())), frozen_encoder_parameters=int(encoder_parameters),
                  head_bytes=head_path.stat().st_size, encoder_bytes_float32=int(encoder_parameters * 4),
                  stopwatch_seconds=watch.seconds, wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'summary.json', report)
    print(json.dumps({k: report[k] for k in ['best_epoch', 'results', 'inference_ms_per_image', 'train_seconds',
                                            'head_parameters', 'head_bytes']}, indent=2))


if __name__ == '__main__':
    main()
