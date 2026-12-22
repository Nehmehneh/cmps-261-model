"""Predict abnormality probabilities from a PNG using the saved model."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True)
    parser.add_argument('--model',default='results/transfer/transfer_model.pt')
    args=parser.parse_args()
    bundle=torch.load(args.model,map_location='cpu',weights_only=True)
    backbone=mobilenet_v3_small(weights=None)
    encoder=nn.Sequential(backbone.features,nn.AdaptiveAvgPool2d(1),nn.Flatten())
    encoder.load_state_dict(bundle['encoder'])
    head=nn.Linear(576,14);head.load_state_dict(bundle['head'])
    encoder.eval();head.eval()
    transform=transforms.Compose([transforms.Resize((256,256)),transforms.Resize((224,224)),
        transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with Image.open(args.image) as image:
        x=transform(image.convert('L').convert('RGB')).unsqueeze(0)
    with torch.inference_mode():
        features=encoder(x)
        p=torch.sigmoid(head((features-bundle['feature_mean'])/bundle['feature_std']))[0]
    classes=json.loads((Path(__file__).resolve().parents[1]/'classes.json').read_text())
    print(json.dumps({classes[str(c)]:float(v) for c,v in enumerate(p)},indent=2))


if __name__=='__main__':
    main()
