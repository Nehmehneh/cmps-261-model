"""Fit and tune the HOG/intensity logistic-regression baseline."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_partitions, scores  # noqa: F401  (scores re-exported for old imports)


def features(path, mode):
    return features_from_image(Image.open(path), mode)


def features_from_image(opened, mode):
    """Same as features(), from an already opened PIL image (used for timing without disk reads)."""
    image=np.asarray(opened.convert('L').resize((128,128)),dtype=np.float32)/255
    # Spatial intensity summaries retain coarse anatomy and local contrast.
    blocks=image.reshape(8,16,8,16).transpose(0,2,1,3).reshape(64,256)
    texture=np.concatenate([blocks.mean(1),blocks.std(1),np.quantile(blocks,[.1,.5,.9],axis=1).ravel()])
    if mode=='intensity':
        return texture.astype(np.float32)
    from skimage.feature import hog  # imported lazily so fit/predict helpers work without scikit-image
    gradient=hog(image,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),block_norm='L2-Hys')
    return np.concatenate([gradient,texture]).astype(np.float32)


def fit_models(x,y,c):
    models=[]
    for k in range(y.shape[1]):
        if len(np.unique(y[:,k]))<2:
            models.append(float(y[:,k].mean()))
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,
                solver='lbfgs',class_weight='balanced',random_state=7057))
            model.fit(x,y[:,k])
            models.append(model)
    return models


def predict(models,x):
    return np.column_stack([np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1] for m in models])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partitions',default='data/processed/image_partitions.csv')
    parser.add_argument('--images',default='data/processed/images')
    parser.add_argument('--output',default='results/baseline')
    args=parser.parse_args()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    # The evaluation split is locked; load_partitions drops it.
    frame=load_partitions(args.partitions)
    missing=[i for i in frame.image_id if not (Path(args.images)/f'{i}.png').exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} required images are missing. Do not silently subsample.')
    train=frame.split.eq('train').values
    tune=frame.split.eq('tune').values
    y=frame[[f'y_{c}' for c in range(14)]].to_numpy()
    trials=[]
    best=None
    for mode in ['intensity','hog_intensity']:
        start=time.perf_counter()
        x=np.stack([features(Path(args.images)/f'{i}.png',mode) for i in frame.image_id])
        feature_seconds=time.perf_counter()-start
        for c in [.001,.01,.1,1,10]:
            start=time.perf_counter()
            models=fit_models(x[train],y[train],c)
            fit_seconds=time.perf_counter()-start
            start=time.perf_counter()
            probabilities=predict(models,x[tune])
            infer_seconds=time.perf_counter()-start
            metrics=scores(y[tune],probabilities)
            ap=[m['average_precision'] for m in metrics if m['average_precision'] is not None]
            score=float(np.mean(ap))
            trial=dict(features=mode,C=c,macro_average_precision=score,
                feature_seconds=feature_seconds,fit_seconds=fit_seconds,
                tuning_inference_seconds=infer_seconds,feature_count=x.shape[1])
            trials.append(trial)
            print(json.dumps(trial),flush=True)
            pd.DataFrame(trials).to_csv(output/'tuning_trials.csv',index=False)
            if best is None or score>best['macro_average_precision']:
                best=trial
                thresholds=[]
                for k in range(14):
                    candidates=np.linspace(.01,.99,99)
                    fs=[f1_score(y[tune,k],probabilities[:,k]>=t,zero_division=0) for t in candidates]
                    thresholds.append(float(candidates[int(np.argmax(fs))]))
                bundle=dict(models=models,thresholds=thresholds,selection=trial)
                joblib.dump(bundle,output/'classical_baseline.joblib')
                np.savez_compressed(output/'tuning_predictions.npz',image_ids=frame.loc[tune,'image_id'].to_numpy(dtype=str),
                    y=y[tune],p=probabilities,thresholds=thresholds)
                pd.DataFrame(scores(y[tune],probabilities,thresholds)).to_csv(output/'per_class_tuning_metrics.csv',index=False)
    best['threshold_metrics_are_tuning_estimates']=True
    best['evaluation_split_used']=False
    (output/'selection.json').write_text(json.dumps(best,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
