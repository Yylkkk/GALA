"""Build a multi-view CIFAR-10N dataset with real human label noise.

Pool: 10,000 CIFAR-10 training images, 1,000 per class (RandomState(0)).
Noisy labels: CIFAR-10N "worse_label" (Wei et al., ICLR 2022); true labels:
original CIFAR-10 labels. Views: global-pooled features of three frozen
ImageNet-pretrained torchvision networks (ResNet-18, DenseNet-121,
MobileNet-V3-Large) on 224x224 inputs.
Written in the same format as the other datasets so that GALA and all
baselines use their usual 80/20 split and loaders unchanged:
NLC-main/dataset/dataset_NLC_AAAI2024/CIFAR10N/IDN-0.40/{X,Y_true,Y_noisy}.pkl
(the folder name only follows the loaders' naming; the noise is human noise).
"""
import os
import pickle
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'data_raw')
OUT = os.path.join(os.path.dirname(HERE), 'NLC-main', 'dataset', 'dataset_NLC_AAAI2024',
                   'CIFAR10N', 'IDN-0.40')
HUMAN_URL = 'https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt'
PER_CLASS = 1000


def extractors():
    m1 = torchvision.models.resnet18(weights='IMAGENET1K_V1')
    m1.fc = nn.Identity()
    m2 = torchvision.models.densenet121(weights='IMAGENET1K_V1')
    m2.classifier = nn.Identity()
    m3 = torchvision.models.mobilenet_v3_large(weights='IMAGENET1K_V1')
    m3.classifier = nn.Identity()
    return [m1, m2, m3]


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    human_path = os.path.join(RAW, 'CIFAR-10_human.pt')
    if not os.path.exists(human_path):
        urllib.request.urlretrieve(HUMAN_URL, human_path)
    human = torch.load(human_path, weights_only=False)
    tf = T.Compose([T.Resize(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = torchvision.datasets.CIFAR10(RAW, train=True, download=True, transform=tf)
    y_true = np.array(ds.targets)
    assert (np.asarray(human['clean_label']) == y_true).all()
    y_noisy = np.asarray(human['worse_label'])

    rs = np.random.RandomState(0)
    idx = np.sort(np.concatenate([rs.choice(np.where(y_true == c)[0], PER_CLASS, replace=False)
                                  for c in range(10)]))
    print('pool', len(idx), 'noise rate', float((y_noisy[idx] != y_true[idx]).mean()), flush=True)

    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=250,
                                         shuffle=False, num_workers=8)
    device = torch.device('cuda')
    X = {}
    for v, m in enumerate(extractors()):
        m = m.to(device).eval()
        feats = []
        with torch.no_grad():
            for xb, _ in loader:
                feats.append(m(xb.to(device)).float().cpu().numpy())
        X[v] = np.concatenate(feats).astype(np.float64)
        print('view', v, X[v].shape, flush=True)
    eye = np.eye(10)
    with open(os.path.join(OUT, 'X.pkl'), 'wb') as f:
        pickle.dump(X, f)
    with open(os.path.join(OUT, 'Y_true.pkl'), 'wb') as f:
        pickle.dump(eye[y_true[idx]], f)
    with open(os.path.join(OUT, 'Y_noisy.pkl'), 'wb') as f:
        pickle.dump(eye[y_noisy[idx]], f)
    np.save(os.path.join(OUT, 'cifar10_train_index.npy'), idx)


if __name__ == '__main__':
    main()
