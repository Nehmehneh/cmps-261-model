"""Train a multi-label head on frozen ImageNet MobileNetV3 features."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader,Dataset
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
from torchvision import transforms

from common import load_partitions, scores


class Images(Dataset):
    def __init__(self,ids,folder,transform):
        self.ids=list(ids)
        self.folder=Path(folder)
        self.transform=transform
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,i):
        with Image.open(self.folder/f'{self.ids[i]}.png') as image:
            return self.transform(image.convert('RGB'))


def encode_images(ids,folder,encoder,batch_size=32):
    """Frozen-encoder features for the given image IDs (order preserved, num_workers=0)."""
    # Keep the complete radiograph; default ImageNet transforms crop its edges.
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    ids=list(ids)
    loader=DataLoader(Images(ids,folder,transform),batch_size=batch_size,num_workers=0)
    rows=[]
    with torch.inference_mode():
        for i,batch in enumerate(loader):
            rows.append(encoder(batch).numpy())
            if (i+1)%20==0:
                print(f'Encoded {min((i+1)*batch_size,len(ids))}/{len(ids)}',flush=True)
    return np.concatenate(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partitions',default='data/processed/image_partitions.csv')
    parser.add_argument('--images',default='data/processed/images')
    parser.add_argument('--output',default='results/transfer')
    parser.add_argument('--epochs',type=int,default=40)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7057)
    np.random.seed(7057)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    frame=load_partitions(args.partitions)
    weights=MobileNet_V3_Small_Weights.DEFAULT
    backbone=mobilenet_v3_small(weights=weights).eval()
    encoder=nn.Sequential(backbone.features,nn.AdaptiveAvgPool2d(1),nn.Flatten()).eval()
    cache=output/'frozen_features.npz'
    started=time.perf_counter()
    if cache.exists():
        saved=np.load(cache)
        if not np.array_equal(saved['ids'],frame.image_id.to_numpy()):
            raise ValueError('Cached features do not match fixed partitions')
        x=saved['x']
        feature_seconds=float(saved['feature_seconds'])
    else:
        x=encode_images(frame.image_id,args.images,encoder)
        feature_seconds=time.perf_counter()-started
        np.savez_compressed(cache,x=x,ids=frame.image_id.to_numpy(dtype=str),feature_seconds=feature_seconds)
    train=frame.split.eq('train').to_numpy()
    tune=frame.split.eq('tune').to_numpy()
    y=frame[[f'y_{c}' for c in range(14)]].to_numpy(dtype=np.float32)
    mean=x[train].mean(0); std=x[train].std(0).clip(.01)
    xt=torch.from_numpy((x[train]-mean)/std)
    xv=torch.from_numpy((x[tune]-mean)/std)
    yt=torch.from_numpy(y[train])
    pos=yt.sum(0)
    pos_weight=((len(yt)-pos)/pos.clamp(min=1)).sqrt().clamp(max=20)
    loss_function=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trials=[]; best=-1
    for weight_decay in [.001,.1]:
        torch.manual_seed(7057)
        head=nn.Linear(x.shape[1],14)
        optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=weight_decay)
        start=time.perf_counter()
        for epoch in range(args.epochs):
            head.train()
            order=torch.randperm(len(xt))
            losses=[]
            for indices in order.split(128):
                optimizer.zero_grad()
                loss=loss_function(head(xt[indices]),yt[indices])
                loss.backward(); optimizer.step()
                losses.append(loss.item())
            head.eval()
            with torch.inference_mode():
                p=torch.sigmoid(head(xv)).numpy()
            metrics=scores(y[tune],p)
            ap=np.mean([m['average_precision'] for m in metrics if m['average_precision'] is not None])
            record=dict(weight_decay=weight_decay,epoch=epoch+1,macro_average_precision=float(ap),
                training_loss=float(np.mean(losses)),head_training_seconds=time.perf_counter()-start)
            trials.append(record)
            if epoch%5==0: print(json.dumps(record),flush=True)
            if ap>best:
                best=ap
                torch.save(dict(head=head.state_dict(),encoder=encoder.state_dict(),
                    feature_mean=torch.from_numpy(mean),feature_std=torch.from_numpy(std),
                    backbone='mobilenet_v3_small',weights=str(weights),seed=7057,
                    selection=record),output/'transfer_model.pt')
                pd.DataFrame(metrics).to_csv(output/'per_class_tuning_metrics.csv',index=False)
                np.savez_compressed(output/'tuning_predictions.npz',p=p,y=y[tune],
                    image_ids=frame.loc[tune,'image_id'].to_numpy(dtype=str))
                summary=dict(**record,feature_extraction_seconds=feature_seconds,
                    frozen_encoder_parameters=sum(q.numel() for q in encoder.parameters()),
                    trainable_parameters=sum(q.numel() for q in head.parameters()),
                    evaluation_split_used=False,backbone_finetuned=False,
                    pretraining='ImageNet supervised classification; no VinDr-CXR pretraining claimed')
                (output/'selection.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        pd.DataFrame(trials).to_csv(output/'tuning_trials.csv',index=False)


if __name__=='__main__':
    main()
