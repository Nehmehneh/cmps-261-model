"""Phase 4: rescale reader boxes to PNG coordinates and build majority / union consensus boxes.

Rescaling: boxes in train.csv are in original DICOM pixels. The converted release's metadata
(_meta.csv in the downloaded release; train_meta.csv in some copies) gives the original size as dim0/dim1. Which of those is the height is not assumed:
both readings are tested against every PNG's aspect ratio and against the box extents, and the
script stops if neither reading clearly fits.

Clustering, per image + class: reader boxes are processed largest first (ties keep file order).
A box joins the existing cluster whose fused box has the highest IoU with it, if that IoU >= 0.4 and
the cluster has no box from the same reader yet; otherwise it starts a new cluster. The fused box is
the coordinate-wise mean of the cluster's boxes.
  majority boxes: clusters with >= 2 distinct readers
  union boxes:    all clusters (>= 1 reader)

Only train and tune images are processed (the evaluation split is locked).
Box CSVs contain annotation-derived data, so they go to data/processed/boxes/ (gitignored);
counts and statistics go to results/phase4/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import CLASS_NAMES, N_CLASSES, load_partitions, write_json
from localization_metrics import iou

COORDS = ['x_min', 'y_min', 'x_max', 'y_max']


def png_sizes(ids, folder, manifest):
    """PNG width/height per image: from png_manifest.csv when present, else read the PNG headers."""
    if manifest and Path(manifest).exists():
        m = pd.read_csv(manifest).set_index('image_id')
        if {'png_width', 'png_height'} <= set(m.columns) and set(ids) <= set(m.index):
            return m.loc[list(ids), ['png_width', 'png_height']].rename(columns={'png_width': 'width', 'png_height': 'height'})
    lookup = {p.stem: p for p in Path(folder).rglob('*.png')}
    missing = [i for i in ids if i not in lookup]
    if missing:
        raise FileNotFoundError(f'{len(missing)} PNGs missing from {folder}, e.g. {missing[:3]}')
    rows = []
    for i in ids:
        with Image.open(lookup[i]) as image:   # header only
            rows.append((i, *image.size))
    return pd.DataFrame(rows, columns=['image_id', 'width', 'height']).set_index('image_id')


def resolve_dimensions(meta, sizes, boxes, tolerance=.02):
    """Decide whether dim0 is the original height or width, using aspect ratios and box extents."""
    joined = sizes.join(meta.set_index('image_id')[['dim0', 'dim1']], how='inner')
    png_aspect = joined.width / joined.height
    readings = {}
    for name, (h, w) in {'dim0=height,dim1=width': ('dim0', 'dim1'), 'dim0=width,dim1=height': ('dim1', 'dim0')}.items():
        aspect = joined[w] / joined[h]
        agree = float((np.abs(np.log(aspect / png_aspect)) < np.log1p(tolerance)).mean())
        extent = boxes.join(joined[[h, w]].rename(columns={h: 'orig_h', w: 'orig_w'}), on='image_id', how='inner')
        inside = float(((extent.x_max <= extent.orig_w + 1) & (extent.y_max <= extent.orig_h + 1)).mean()) if len(extent) else None
        readings[name] = dict(aspect_ratio_agreement=agree, boxes_within_original_size=inside, height=h, width=w)
    best = max(readings, key=lambda k: (readings[k]['aspect_ratio_agreement'], readings[k]['boxes_within_original_size'] or 0))
    other = [k for k in readings if k != best][0]
    square_share = float((np.abs(np.log(png_aspect)) < np.log1p(tolerance)).mean())
    decision = dict(chosen=best, readings=readings, square_png_share=square_share, images_compared=len(joined))
    if readings[best]['aspect_ratio_agreement'] < .99 or (readings[best]['boxes_within_original_size'] or 1) < .99:
        raise ValueError(f'dim0/dim1 meaning unclear: {json.dumps(decision, indent=2)}')
    if square_share > .9 and readings[other]['aspect_ratio_agreement'] > .99:
        # Square images cannot separate the two readings by aspect ratio; fall back on box extents.
        b0, b1 = readings[best]['boxes_within_original_size'], readings[other]['boxes_within_original_size']
        if b0 is None or b1 is None or abs(b0 - b1) < 1e-3:
            raise ValueError(f'dim0/dim1 meaning cannot be determined: {json.dumps(decision, indent=2)}')
    return readings[best]['height'], readings[best]['width'], decision


def cluster_boxes(group, threshold=.4):
    """Greedy reader-aware clustering for one image + class. Returns a list of member-index lists."""
    boxes = group[COORDS].to_numpy(dtype=float)
    readers = group.rad_id.to_numpy()
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-area, kind='stable')
    clusters, fused = [], []
    for k in order:
        best, best_iou = None, -1.
        for j, members in enumerate(clusters):
            if readers[k] in {readers[m] for m in members}:
                continue
            overlap = float(iou(fused[j], boxes[k][None, :])[0])
            if overlap > best_iou:
                best, best_iou = j, overlap
        if best is not None and best_iou >= threshold:
            clusters[best].append(k)
            fused[best] = boxes[clusters[best]].mean(axis=0)
        else:
            clusters.append([k])
            fused.append(boxes[k].copy())
    return clusters, fused


def area_stats(frame):
    fraction = frame.area_fraction
    return dict(boxes=int(len(frame)), median_area_fraction=float(fraction.median()) if len(frame) else None,
                q25_area_fraction=float(fraction.quantile(.25)) if len(frame) else None,
                q75_area_fraction=float(fraction.quantile(.75)) if len(frame) else None,
                share_below_1pct=float((fraction < .01).mean()) if len(frame) else None,
                share_below_0_25pct=float((fraction < .0025).mean()) if len(frame) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='data/raw/train.csv')
    parser.add_argument('--meta', default='data/png512/_meta.csv')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--manifest', default='data/processed/png_manifest.csv')
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--boxes-output', default='data/processed/boxes')
    parser.add_argument('--output', default='results/phase4')
    parser.add_argument('--iou', type=float, default=.4)
    parser.add_argument('--include-evaluation', action='store_true',
                        help='Phase 8 only: also build boxes for the evaluation split (needs results/EVAL_UNLOCKED)')
    args = parser.parse_args()
    started = time.perf_counter()
    boxes_out, out = Path(args.boxes_output), Path(args.output)
    boxes_out.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    # train + tune only, unless the evaluation split is unlocked for Phase 8
    frame = load_partitions(args.partitions, allow_evaluation=args.include_evaluation)
    split = frame.set_index('image_id').split
    raw = pd.read_csv(args.csv)
    raw = raw[raw.image_id.isin(split.index)]
    abnormal = raw[raw.class_id < N_CLASSES].dropna(subset=COORDS).copy()
    meta = pd.read_csv(args.meta)
    meta_columns = list(meta.columns)
    sizes = png_sizes(split.index.tolist(), args.png, args.manifest)
    h_col, w_col, decision = resolve_dimensions(meta, sizes, abnormal)

    dims = meta.set_index('image_id')[[h_col, w_col]].rename(columns={h_col: 'orig_height', w_col: 'orig_width'})
    abnormal = abnormal.join(dims, on='image_id').join(sizes, on='image_id')
    if abnormal[['orig_height', 'width']].isna().any().any():
        raise ValueError('some annotated images lack metadata or PNG size')
    sx, sy = abnormal.width / abnormal.orig_width, abnormal.height / abnormal.orig_height
    for c, s, limit in [('x_min', sx, 'width'), ('x_max', sx, 'width'), ('y_min', sy, 'height'), ('y_max', sy, 'height')]:
        abnormal[c] = (abnormal[c] * s).clip(0, abnormal[limit])
    degenerate = (abnormal.x_max <= abnormal.x_min) | (abnormal.y_max <= abnormal.y_min)
    abnormal = abnormal[~degenerate]
    abnormal['split'] = abnormal.image_id.map(split)
    abnormal[['image_id', 'split', 'class_id', 'rad_id', *COORDS, 'width', 'height']].to_csv(
        boxes_out / 'reader_boxes_png.csv', index=False)

    clusters = []
    for (image_id, class_id), group in abnormal.groupby(['image_id', 'class_id'], sort=True):
        members, fused = cluster_boxes(group, args.iou)
        for m, box in zip(members, fused):
            readers = sorted(set(group.rad_id.to_numpy()[m]))
            clusters.append(dict(image_id=image_id, split=split[image_id], class_id=int(class_id),
                                 x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3],
                                 n_readers=len(readers), readers=';'.join(readers), n_boxes=len(m)))
    clusters = pd.DataFrame(clusters, columns=['image_id', 'split', 'class_id', *COORDS, 'n_readers', 'readers', 'n_boxes'])
    clusters = clusters.join(sizes, on='image_id')
    clusters['area_fraction'] = ((clusters.x_max - clusters.x_min) * (clusters.y_max - clusters.y_min)
                                 / (clusters.width * clusters.height))
    majority = clusters[clusters.n_readers >= 2]
    clusters.to_csv(boxes_out / 'union_boxes.csv', index=False)
    majority.to_csv(boxes_out / 'majority_boxes.csv', index=False)

    rows = []
    labels = frame.set_index('image_id')
    for s in [x for x in ['train', 'tune', 'evaluation'] if x in set(frame.split)]:
        ids = labels.index[labels.split.eq(s)]
        for c in range(N_CLASSES):
            positive = set(ids[labels.loc[ids, f'y_{c}'].eq(1)])
            maj = majority[(majority.split == s) & (majority.class_id == c)]
            uni = clusters[(clusters.split == s) & (clusters.class_id == c)]
            with_box = set(maj.image_id)
            rows.append(dict(split=s, class_id=c, class_name=CLASS_NAMES[c], images=len(ids),
                             majority_label_images=len(positive), images_with_majority_box=len(with_box),
                             majority_positive_without_consensus_box=len(positive - with_box),
                             consensus_box_on_majority_negative=len(with_box - positive),
                             majority_boxes=len(maj), union_boxes=len(uni),
                             reader_boxes=int(((abnormal.split == s) & (abnormal.class_id == c)).sum()),
                             **{f'majority_{k}': v for k, v in area_stats(maj).items() if k != 'boxes'},
                             **{f'union_{k}': v for k, v in area_stats(uni).items() if k != 'boxes'}))
    stats = pd.DataFrame(rows)
    stats.to_csv(out / 'consensus_box_stats.csv', index=False)
    report = dict(metadata_file=args.meta, metadata_columns=meta_columns, dimension_decision=decision,
                  rescaling='x * png_width / original_width, y * png_height / original_height, clipped to the image',
                  clustering=f'greedy, largest box first, IoU >= {args.iou} with the fused box, one box per reader per cluster',
                  reader_boxes=int(len(abnormal)), degenerate_boxes_dropped=int(degenerate.sum()),
                  clusters=int(len(clusters)), majority_boxes=int(len(majority)),
                  majority_boxes_by_split=majority.split.value_counts().to_dict(),
                  reader_count_per_cluster=clusters.n_readers.value_counts().sort_index().to_dict(),
                  same_reader_multiple_boxes_per_image_class=int(abnormal.duplicated(['image_id', 'class_id', 'rad_id']).sum()),
                  evaluation_split_processed=bool(args.include_evaluation), wall_clock_seconds=time.perf_counter() - started)
    write_json(out / 'consensus_boxes.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
