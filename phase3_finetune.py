"""Phase 3: limited fine-tuning of MobileNetV3-Small at 224 px (CPU).

* Starts from the frozen ImageNet encoder of the saved transfer model; unfreezes the last --unfreeze feature blocks
  (default 3). BatchNorm running statistics stay frozen (backbone kept in eval mode) for stable small-batch training.
* A fresh linear head (seeded). The saved head is not reused: it was trained on all of train, including the holdout
  used for early stopping here.
* Light augmentation on training images only: rotation +/- 7 degrees, brightness and contrast +/- 10%, no flip.
* Train on the 'fit' 80% of train; early stopping on holdout macro AP (patience --patience); a hard --max-minutes
  budget (the best epoch so far is kept). Tune is only scored at the end, with the same metrics as phase3_ablations.
* Weighted BCE with the transfer model's pos_weight rule; --soft trains on reader vote fractions instead.
DataLoader uses num_workers=0.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from common import ROOT, SEED, write_json
from phase3_ablations import OUT, Context, bench, load_images

NORMALIZE = transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])
TRAIN_TF = transforms.Compose([transforms.RandomRotation(7), transforms.ColorJitter(brightness=.1, contrast=.1),
                               transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])


class Images(Dataset):
    def __init__(self, folder, ids, targets, transform):
        self.folder, self.ids, self.targets, self.transform = Path(folder), list(ids), targets, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        with Image.open(self.folder / f'{self.ids[k]}.png') as im:
            x = self.transform(im.convert('RGB'))
        return x, torch.from_numpy(self.targets[k].astype(np.float32))


class Model(nn.Module):
    def __init__(self, unfreeze):
        super().__init__()
        bundle = torch.load(ROOT / 'results/transfer/transfer_model.pt', map_location='cpu', weights_only=True)
        net = mobilenet_v3_small(weights=None)
        encoder = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        encoder.load_state_dict(bundle['encoder'])
        self.features = encoder[0]
        for p in self.features.parameters():
            p.requires_grad = False
        for block in self.features[-unfreeze:]:
            for p in block.parameters():
                p.requires_grad = True
        torch.manual_seed(SEED)
        self.head = nn.Linear(576, 14)

    def forward(self, x):
        return self.head(torch.flatten(nn.functional.adaptive_avg_pool2d(self.features(x), 1), 1))

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()                  # BatchNorm statistics stay frozen
        return self


def predict(model, loader):
    model.eval()
    out = []
    with torch.inference_mode():
        for x, _ in loader:
            out.append(torch.sigmoid(model(x)).numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partitions', default='data/processed/image_partitions.csv')
    parser.add_argument('--images', default='data/processed/images')
    parser.add_argument('--png', default='data/png512')
    parser.add_argument('--unfreeze', type=int, default=3)
    parser.add_argument('--soft', action='store_true')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--max-minutes', type=float, default=90)
    parser.add_argument('--lr-backbone', type=float, default=1e-4)
    parser.add_argument('--lr-head', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, default=0, help='testing only: use the first N fit images')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--only', default=None)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    ctx = Context(args)
    name = f"mnv3s_224_ft{args.unfreeze}{'_soft' if args.soft else ''}{'_TEST' if args.limit else ''}"
    targets = ctx.soft if args.soft else ctx.y.astype(float)
    fit_idx = np.flatnonzero(ctx.mask['fit'])[:args.limit or None]
    loaders = {}
    generator = torch.Generator().manual_seed(SEED)
    loaders['fit'] = DataLoader(Images(args.images, ctx.ids[fit_idx], targets[fit_idx], TRAIN_TF), batch_size=args.batch_size,
                                shuffle=True, num_workers=0, generator=generator)
    for part in ['select', 'tune']:
        idx = np.flatnonzero(ctx.mask[part])
        loaders[part] = DataLoader(Images(args.images, ctx.ids[idx], targets[idx], EVAL_TF), batch_size=64, num_workers=0)

    model = Model(args.unfreeze)
    fit_targets = torch.from_numpy(targets[fit_idx].astype(np.float32))
    pos = fit_targets.sum(0)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=((len(fit_targets) - pos) / pos.clamp(min=1)).sqrt().clamp(max=20))
    optimizer = torch.optim.AdamW([{'params': [p for p in model.features.parameters() if p.requires_grad], 'lr': args.lr_backbone},
                                   {'params': model.head.parameters(), 'lr': args.lr_head}], weight_decay=.01)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history, best, stale, stop_reason = [], (-1., None, 0), 0, 'max epochs'
    train_start = time.perf_counter()
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for x, yb in loaders['fit']:
            optimizer.zero_grad()
            loss = loss_function(model(x), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        ap = ctx.macro_ap('select', predict(model, loaders['select']))
        history.append(dict(epoch=epoch + 1, training_loss=float(np.mean(losses)), holdout_macro_ap=ap,
                            epoch_seconds=time.perf_counter() - t0))
        print(json.dumps(history[-1]), flush=True)
        if ap > best[0]:
            best, stale = (ap, {k: v.clone() for k, v in model.state_dict().items()}, epoch + 1), 0
        else:
            stale += 1
        elapsed = (time.perf_counter() - train_start) / 60
        if stale >= args.patience:
            stop_reason = f'early stopping (no holdout gain for {args.patience} epochs)'
            break
        if elapsed + history[-1]['epoch_seconds'] / 60 > args.max_minutes:
            stop_reason = f'time budget ({args.max_minutes} min) reached'
            break
    train_seconds = time.perf_counter() - train_start
    model.load_state_dict(best[1])
    model.eval()
    p_sel, p_tune = predict(model, loaders['select']), predict(model, loaders['tune'])
    torch.save(dict(state=model.state_dict(), unfreeze=args.unfreeze, soft=args.soft, best_epoch=best[2]), OUT / f'{name}.pt')

    images = load_images(args.images, ctx.bench_ids)

    def feature_fn(ims):
        return torch.stack([EVAL_TF(i.convert('RGB')) for i in ims])

    def output_fn(x):
        with torch.inference_mode():
            return torch.sigmoid(model(x)).numpy()
    cost = dict(params_trainable=int(trainable), params_total=int(sum(p.numel() for p in model.parameters())), feature_dims=576,
                feature_seconds_all_images=0.0, train_seconds_including_selection=train_seconds,
                **bench(feature_fn, output_fn, images))
    ctx.record(name, 'transfer', 'mnv3s_224_linear', p_sel, p_tune, cost,
               notes=f"MobileNetV3-Small 224 px fine-tuned (last {args.unfreeze} blocks, augmentation"
                     f"{', soft targets' if args.soft else ''}); {stop_reason}",
               selected=dict(epoch=best[2], holdout_ap_by_epoch=[h['holdout_macro_ap'] for h in history]))
    write_json(OUT / f'{name}_history.json', dict(history=history, stop_reason=stop_reason, best_epoch=best[2],
                                                   trainable_parameters=trainable, wall_clock_seconds=time.perf_counter() - started))


if __name__ == '__main__':
    main()
