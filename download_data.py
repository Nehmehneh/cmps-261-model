"""Acquire the annotation CSV and the pinned 512px PNG release, in the layout every script expects.

Accept the official competition terms before running this script. Competition annotations need Kaggle
authentication (kagglehub); credentials must be stored locally and never committed. This script does not download
the 206 GB DICOM archive.

Target layout (the one used for every result in this repository):
    data/raw/train.csv              competition annotations
    data/png512/<image_id>.png      the 15,000 training PNGs, in ONE flat folder (no train/ subfolder)
    data/png512/_meta.csv           image_id,dim0,dim1: original DICOM size (consensus_boxes.py decides which
                                    of dim0/dim1 is the height; on our copy dim0 = height)

The release is downloaded to data/png512_download/ and then arranged into that layout: the folder holding the
training PNGs is flattened into data/png512/, and the metadata CSV (named _meta.csv or train_meta.csv,
depending on the copy) is saved as data/png512/_meta.csv with only the training IDs. Test-set PNGs are not copied.

    python src\\download_data.py            download if needed, arrange, verify
    python src\\download_data.py --check    only verify an existing layout (no download)
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = 'vinbigdata-chest-xray-abnormalities-detection'
PNG_RELEASE = 'xhlulu/vinbigdata-chest-xray-png-512px-original-ratio/versions/1'
N_TRAIN = 15000


def train_ids(raw):
    return set(pd.read_csv(raw / 'train.csv', usecols=['image_id']).image_id)


def verify(png, ids):
    """Return a list of problems with data/png512 (empty list = layout is correct)."""
    problems = []
    if not png.is_dir():
        return [f'{png} does not exist']
    found = {p.stem for p in png.glob('*.png')}
    if missing := ids - found:
        problems.append(f'{len(missing)} of {len(ids)} training PNGs are missing from {png} (flat folder)')
    if extra := found - ids:
        problems.append(f'{len(extra)} PNGs in {png} are not training images')
    meta = png / '_meta.csv'
    if not meta.exists():
        problems.append(f'{meta} is missing')
    else:
        table = pd.read_csv(meta)
        if not {'image_id', 'dim0', 'dim1'} <= set(table.columns):
            problems.append(f'{meta} lacks image_id/dim0/dim1 columns')
        elif missing_meta := ids - set(table.image_id):
            problems.append(f'{meta} has no entry for {len(missing_meta)} training images')
    return problems


def arrange(staging, png, ids):
    """Flatten a downloaded release in `staging` into png/<id>.png + png/_meta.csv (training images only)."""
    by_folder = {}
    for path in staging.rglob('*.png'):
        if path.stem in ids:
            by_folder.setdefault(path.parent, []).append(path)
    if not by_folder:
        raise SystemExit(f'no training PNGs found under {staging}')
    folder, paths = max(by_folder.items(), key=lambda item: len(item[1]))
    if len({p.stem for p in paths}) != len(ids):
        raise SystemExit(f'{folder} holds {len(paths)} of the {len(ids)} training PNGs; the release looks incomplete')
    metas = [p for p in staging.rglob('*.csv')
             if {'image_id', 'dim0', 'dim1'} <= set(pd.read_csv(p, nrows=1).columns)]
    tables = [pd.read_csv(p) for p in metas]
    tables = [t for t in tables if ids <= set(t.image_id)]
    if not tables:
        raise SystemExit(f'no metadata CSV with image_id,dim0,dim1 covering all training images under {staging}')
    png.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = png / path.name
        if not target.exists():
            shutil.copy2(path, target)
    meta = tables[0]
    meta[meta.image_id.isin(ids)][['image_id', 'dim0', 'dim1']].to_csv(png / '_meta.csv', index=False)
    print(f'Arranged {len(paths)} PNGs from {folder} and the metadata into {png}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='only verify the existing layout')
    parser.add_argument('--raw', default=str(ROOT / 'data/raw'))
    parser.add_argument('--png', default=str(ROOT / 'data/png512'))
    parser.add_argument('--staging', default=str(ROOT / 'data/png512_download'))
    args = parser.parse_args()
    raw, png, staging = Path(args.raw), Path(args.png), Path(args.staging)

    if not (raw / 'train.csv').exists():
        if args.check:
            sys.exit(f'{raw / "train.csv"} is missing')
        import kagglehub
        raw.mkdir(parents=True, exist_ok=True)
        kagglehub.competition_download(COMPETITION, path='train.csv', output_dir=str(raw))
    ids = train_ids(raw)
    if len(ids) != N_TRAIN:
        sys.exit(f'train.csv lists {len(ids)} images, expected {N_TRAIN}')

    problems = verify(png, ids)
    if problems and not args.check:
        if not any(staging.rglob('*.png')):
            import kagglehub
            print('Downloading the 512px PNG release (about 1.70 GB compressed).', flush=True)
            kagglehub.dataset_download(PNG_RELEASE, output_dir=str(staging))
        arrange(staging, png, ids)
        problems = verify(png, ids)
    if problems:
        sys.exit('Layout check FAILED:\n  ' + '\n  '.join(problems))
    print(f'Layout OK: {raw / "train.csv"}; {N_TRAIN} PNGs and _meta.csv in {png}. '
          f'{staging} can be deleted once this passes.')


if __name__ == '__main__':
    main()
