#!/usr/bin/env python3
"""Train the exact proposal CNN. Example: python train.py --data /path/NEU-CLS"""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import CNN, CLASSES, load_images, accuracy, write_json

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out',default='artifacts')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=295)
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args()
    if args.epochs < 1: p.error('--epochs must be >=1')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    x,y,names,hashes = load_images(args.data)
    rng = np.random.default_rng(args.seed)
    train,test = [],[]
    for c in range(6):
        idx = np.flatnonzero(y.numpy()==c); rng.shuffle(idx)
        ntest = max(1,round(0.2*len(idx)))
        test.extend(idx[:ntest].tolist()); train.extend(idx[ntest:].tolist())
    train.sort(); test.sort()
    split = {'seed':args.seed,'classes':CLASSES,'paths':names,'sha256':hashes,
             'labels':y.tolist(),'train':train,'test':test}
    out = Path(args.out); out.mkdir(parents=True,exist_ok=True)
    write_json(out/'split.json',split)
    print(f'{len(x)} images; train={len(train)}, test={len(test)}; classes={CLASSES}',flush=True)
    model = CNN()
    opt = torch.optim.Adam(model.parameters(),lr=args.lr)
    history = []
    for epoch in range(1,args.epochs+1):
        model.train(); correct=0; loss_sum=0.0
        order = torch.tensor(train)[torch.randperm(len(train))]
        for start in range(0,len(order),args.batch_size):
            ids = order[start:start+args.batch_size]
            xb = x[ids].clone()
            # Small, label-preserving horizontal and vertical flips, training only.
            h = torch.rand(len(ids)) < .5; v = torch.rand(len(ids)) < .5
            xb[h] = xb[h].flip(-1); xb[v] = xb[v].flip(-2)
            opt.zero_grad(); logits = model(xb); loss = F.cross_entropy(logits,y[ids])
            loss.backward(); opt.step()
            correct += int((logits.argmax(1)==y[ids]).sum())
            loss_sum += float(loss.detach())*len(ids)
        model.eval()
        test_acc = accuracy(model,x,y,test,args.batch_size)
        row = {'epoch':epoch,'loss':loss_sum/len(train),'train_accuracy':correct/len(train),
               'test_accuracy':test_acc}
        history.append(row)
        print(f'Epoch {epoch:02d}/{args.epochs}: loss={row["loss"]:.4f} train={row["train_accuracy"]:.2%} test={test_acc:.2%}',flush=True)
    # Final epoch, not best test epoch: do not select a checkpoint on the test split.
    torch.save({'state_dict':model.state_dict(),'split':split,'epochs':args.epochs,
                'preprocess':'PIL grayscale, bilinear 64x64, float32 /255','seed':args.seed},out/'model.pt')
    write_json(out/'history.json',history)
    print(f'Saved {out}/model.pt and split.json. Quantization calibration must use train only.')
if __name__ == '__main__': main()
