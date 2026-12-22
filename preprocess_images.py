"""Convert official DICOM images to normalized PNGs with an auditable manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_modality_lut
from PIL import Image


def convert(source, destination, size):
    ds = pydicom.dcmread(source)
    array = np.asarray(apply_modality_lut(ds.pixel_array, ds), dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('Expected a finite, single-frame grayscale radiograph')
    original_height, original_width = array.shape
    low, high = np.percentile(array, [.5, 99.5])
    if high <= low:
        raise ValueError('Degenerate image intensity range')
    array = np.clip((array-low)/(high-low), 0, 1)
    if str(ds.PhotometricInterpretation) == 'MONOCHROME1':
        array = 1-array
    elif str(ds.PhotometricInterpretation) != 'MONOCHROME2':
        raise ValueError('Unsupported photometric interpretation')
    pixels = np.rint(array*255).astype(np.uint8)
    pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
    scale = size/max(original_width, original_height)
    width = max(1, round(original_width*scale))
    height = max(1, round(original_height*scale))
    resized = Image.fromarray(pixels).resize((width,height), Image.Resampling.BILINEAR)
    canvas = Image.new('L', (size,size), color=0)
    pad_x, pad_y = (size-width)//2, (size-height)//2
    canvas.paste(resized,(pad_x,pad_y))
    destination.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(destination)
    return dict(original_width=original_width,original_height=original_height,
                resized_width=width,resized_height=height,
                scale_x=width/original_width,scale_y=height/original_height,
                pad_x=pad_x,pad_y=pad_y,low=float(low),high=float(high),
                pixel_sha256=pixel_hash,
                photometric=str(ds.PhotometricInterpretation))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',default='data/processed/images')
    parser.add_argument('--size',type=int,default=256)
    args=parser.parse_args()
    destination=Path(args.output)
    destination.mkdir(parents=True,exist_ok=True)
    sources=sorted(Path(args.input).rglob('*.dicom'))+sorted(Path(args.input).rglob('*.dcm'))
    if not sources:
        raise FileNotFoundError('No DICOM files found')
    if len({p.stem for p in sources}) != len(sources):
        raise ValueError('Duplicate image identifiers across input directories')
    rows=[]
    errors=[]
    for i,source in enumerate(sources):
        try:
            row=convert(source,destination/f'{source.stem}.png',args.size)
            rows.append(dict(image_id=source.stem,**row))
        except Exception as error:
            errors.append(dict(image_id=source.stem,error=str(error)))
        if (i+1)%100==0:
            print(f'Processed {i+1}/{len(sources)}',flush=True)
    pd.DataFrame(rows).to_csv(destination.parent/'image_manifest.csv',index=False)
    (destination.parent/'conversion_errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
    print(f'Converted {len(rows)} images; {len(errors)} failures')
    if errors:
        raise RuntimeError('Review conversion_errors.json before training')


if __name__=='__main__':
    main()
