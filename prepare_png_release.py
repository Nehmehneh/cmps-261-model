"""Match the converted PNG images to official training IDs and partitions."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default='data/png512')
    parser.add_argument('--partitions',default='data/processed/image_partitions.csv')
    parser.add_argument('--output',default='data/processed/images')
    args=parser.parse_args()
    source=Path(args.source)
    destination=Path(args.output)
    destination.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(args.partitions)
    lookup={}
    for path in source.rglob('*.png'):
        if path.stem in lookup:
            raise ValueError(f'Duplicate source image ID {path.stem}')
        lookup[path.stem]=path
    missing=set(table.image_id)-set(lookup)
    if missing:
        raise ValueError(f'{len(missing)} official training images are absent')
    manifest=[]
    for i,image_id in enumerate(table.image_id):
        path=lookup[image_id]
        with Image.open(path) as opened:
            image=opened.convert('L')
            image.load()
            w,h=image.size
            normalized=image.resize((256,256),Image.Resampling.BILINEAR)
            normalized.save(destination/f'{image_id}.png')
            # The chosen conversion is a square resize; use separate x/y scales for boxes.
            manifest.append(dict(image_id=image_id,png_width=w,png_height=h,
                pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                output_sha256=hashlib.sha256(normalized.tobytes()).hexdigest()))
        if (i+1)%1000==0:
            print(f'Prepared {i+1}/{len(table)}',flush=True)
    manifest=pd.DataFrame(manifest)
    manifest.to_csv(destination.parent/'png_manifest.csv',index=False)
    # Exact pixel duplicates are grouped before allowing experiments.
    merged=table.merge(manifest[['image_id','output_sha256']],on='image_id')
    crossing=merged.groupby('output_sha256').split.nunique()
    duplicate_groups=crossing[crossing>1].index
    if len(duplicate_groups):
        # Assign duplicates to the earliest priority split to avoid training/evaluation overlap.
        priority={'train':0,'tune':1,'evaluation':2}
        for digest in duplicate_groups:
            rows=merged[merged.output_sha256==digest]
            chosen=min(rows.split,key=priority.get)
            table.loc[table.image_id.isin(rows.image_id),'split']=chosen
        table.to_csv(args.partitions,index=False)
    support=[]
    for split,part in table.groupby('split'):
        for c in range(14):
            support.append(dict(split=split,class_id=c,positive=int(part[f'y_{c}'].sum()),negative=int((1-part[f'y_{c}']).sum())))
    pd.DataFrame(support).to_csv(destination.parent/'class_support.csv',index=False)
    report=dict(source='xhlulu/vinbigdata-chest-xray-png-512px-original-ratio',
        source_images_found=len(lookup),matched_official_training_images=len(table),
        missing_official_training_images=len(missing),
        exact_duplicate_output_groups=int((manifest.groupby('output_sha256').size()>1).sum()),
        cross_split_groups_reassigned=len(duplicate_groups),
        final_split_sizes=table.split.value_counts().to_dict(),
        preprocessing='Community DICOM-to-PNG conversion, then grayscale 256x256 bilinear square resize. Original DICOM intensity processing is inherited, not reproduced locally.',
        near_duplicate_audit_completed=False)
    (destination.parent/'png_release_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
