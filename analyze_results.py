"""Create the tuning-set comparison tables and flag high-error examples."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_partitions, scores


def main():
    root=Path(__file__).resolve().parents[1]
    partitions=load_partitions(root/'data/processed/image_partitions.csv').set_index('image_id')
    rows=[]
    class_rows=[]
    failures=[]
    for name in ['baseline','transfer']:
        folder=root/'results'/name
        predictions=np.load(folder/'tuning_predictions.npz')
        ids=predictions['image_ids']
        y,p=predictions['y'],predictions['p']
        train_labels=partitions[partitions.split=='train'][[f'y_{c}' for c in range(14)]].to_numpy()
        prevalence=train_labels.mean(axis=0)
        threshold=predictions['thresholds'] if 'thresholds' in predictions else None
        per_class=scores(y,p,threshold)
        for record in per_class:
            class_rows.append(dict(model=name,**record))
        selection=json.loads((folder/'selection.json').read_text())
        aggregate=dict(model=name,n=len(ids),
            f1_threshold_policy='per-class tuning-optimized' if threshold is not None else 'fixed 0.5',
            macro_prevalence_reference=float(y.mean(axis=0).mean()),
            macro_average_precision=float(np.mean([m['average_precision'] for m in per_class if m['average_precision'] is not None])),
            macro_roc_auc=float(np.mean([m['roc_auc'] for m in per_class if m['roc_auc'] is not None])),
            macro_f1=float(np.mean([m['f1'] for m in per_class])),
            mean_brier=float(np.mean((p-y)**2)),selection=selection)
        aggregate['training_prevalence_brier_reference']=float(np.mean((y-prevalence)**2))
        groups=partitions.loc[ids,'disagreement'].to_numpy(dtype=bool)
        for label,mask in [('agreement',~groups),('disagreement',groups)]:
            aggregate[f'{label}_n']=int(mask.sum())
            aggregate[f'{label}_brier']=float(np.mean((p[mask]-y[mask])**2)) if mask.sum() else None
        rows.append(aggregate)
        error=np.abs(p-y)
        for flat in np.argsort(error.ravel())[-30:][::-1]:
            i,c=np.unravel_index(flat,error.shape)
            failures.append(dict(model=name,image_id=ids[i],class_id=c,target=int(y[i,c]),
                probability=float(p[i,c]),disagreement=bool(groups[i]),
                kind='false positive tendency' if y[i,c]==0 else 'false negative tendency'))
    destination=root/'results'
    (destination/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    pd.DataFrame(class_rows).to_csv(destination/'per_class_comparison.csv',index=False)
    pd.DataFrame(failures).to_csv(destination/'high_error_examples.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    data=pd.DataFrame(class_rows)
    for offset,name in [(-.18,'baseline'),(.18,'transfer')]:
        part=data[data.model==name]
        ax.bar(part.class_id+offset,part.average_precision,width=.36,label=name)
    ax.set(xlabel='Abnormality class ID',ylabel='Validation average precision',ylim=(0,1),xticks=range(14))
    ax.legend(); fig.tight_layout(); fig.savefig(destination/'per_class_average_precision.png',dpi=180)
    plt.close(fig)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
