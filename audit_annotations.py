"""Check annotation quality and create the fixed image-level splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare(csv_path, output, seed=7057):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(csv_path)
    required = {'image_id', 'class_id', 'rad_id', 'x_min', 'y_min', 'x_max', 'y_max'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {required - set(frame.columns)}')
    if frame[['image_id', 'class_id', 'rad_id']].isna().any().any():
        raise ValueError('Missing image, class, or reader identifiers')
    if not frame.class_id.isin(range(15)).all():
        raise ValueError('Expected the Kaggle 14 abnormality classes plus No finding')
    votes = frame[['image_id', 'rad_id', 'class_id']].drop_duplicates()
    readers = votes.groupby('image_id').rad_id.nunique()
    counts = votes[votes.class_id < 14].groupby(['image_id', 'class_id']).size().unstack(fill_value=0)
    counts = counts.reindex(index=readers.index, columns=range(14), fill_value=0)
    soft = counts.div(readers, axis=0)
    majority = (soft > .5).astype(int)
    union = (counts > 0).astype(int)
    labels = pd.DataFrame({'image_id': readers.index, 'reader_count': readers.values})
    for c in range(14):
        labels[f'y_{c}'] = majority[c].values
        labels[f'union_{c}'] = union[c].values
        labels[f'vote_{c}'] = soft[c].values
    labels['disagreement'] = ((soft > 0) & (soft < 1)).any(axis=1).values
    labels['any_abnormality'] = majority.any(axis=1).values.astype(int)
    # Fixed image-level split; report that this is not verified patient separation.
    dev, test = train_test_split(labels.index, test_size=.15, random_state=seed,
                                 stratify=labels.any_abnormality)
    train, tune = train_test_split(dev, test_size=round(.15*len(labels)), random_state=seed,
                                   stratify=labels.loc[dev, 'any_abnormality'])
    labels['split'] = ''
    for name, indices in [('train', train), ('tune', tune), ('evaluation', test)]:
        labels.loc[indices, 'split'] = name
    abnormal = frame[frame.class_id < 14]
    coords = abnormal[['x_min', 'y_min', 'x_max', 'y_max']]
    valid = (coords.notna().all(axis=1) & (coords.x_min >= 0) & (coords.y_min >= 0)
             & (coords.x_max > coords.x_min) & (coords.y_max > coords.y_min))
    reader_flags = votes.assign(abnormal=votes.class_id < 14, normal=votes.class_id == 14)
    conflict = reader_flags.groupby(['image_id', 'rad_id'])[['abnormal', 'normal']].max().all(axis=1)
    support = []
    for split, part in labels.groupby('split'):
        for c in range(14):
            support.append({'split': split, 'class_id': c, 'positive': int(part[f'y_{c}'].sum()),
                            'negative': int((1-part[f'y_{c}']).sum())})
    pd.DataFrame(support).to_csv(output / 'class_support.csv', index=False)
    labels.to_csv(output / 'image_partitions.csv', index=False)
    summary = {
        'source_sha256': hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
        'seed': seed, 'rows': len(frame), 'images': len(labels),
        'reader_count_distribution': readers.value_counts().sort_index().to_dict(),
        'exact_duplicate_annotation_rows': int(frame.duplicated().sum()),
        'invalid_abnormal_boxes': int((~valid).sum()),
        'contradictory_reader_image_pairs': int(conflict.sum()),
        'images_with_label_disagreement': int(labels.disagreement.sum()),
        'split_sizes': labels.split.value_counts().to_dict(),
        'patient_independent_split_verified': False,
        'target_policy': 'strict majority of distinct reader votes per image and class',
        'split_stratification': 'any majority-vote abnormality; inspect rare-class support separately',
    }
    (output / 'annotation_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output', default='data/processed')
    parser.add_argument('--seed', type=int, default=7057)
    args = parser.parse_args()
    prepare(args.csv, args.output, args.seed)
