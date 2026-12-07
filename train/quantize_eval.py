#!/usr/bin/env python3
"""Calibrate on training images, evaluate float/Q16/Q8 on the held-out split."""
import argparse
import hashlib
from pathlib import Path
import torch
from common import restore, accuracy, calibrate, FixedCNN, LAYERS, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True); p.add_argument('--out',default='artifacts')
    p.add_argument('--threads',type=int,default=4); p.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    out=Path(a.out); model,x,y,split=restore(out/'model.pt',a.data)
    float_acc=accuracy(model,x,y,split['test'],a.batch_size)
    cfg={'model_sha256':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),
         'calibration':'all training images only, no augmentation','classes':split['classes'],
         'rounding':'AP_RND: floor(x*2^F+0.5), ties toward positive infinity',
         'overflow':'AP_SAT signed saturation at each activation/weight assignment',
         'accumulator':'exact signed int64; bias rounded to F_input+F_weight; no intermediate narrowing',
         'requantization':'once per full dot product after bias and ReLU; pool preserves scale',
         'accuracy':{'float':float_acc},'formats':{}}
    table=['| Mode | Test correct / total | Accuracy | Change vs float (pp) |',
           '|---|---:|---:|---:|',
           f'| float32 | {round(float_acc*len(split["test"]))} / {len(split["test"])} | {float_acc:.4%} | 0 |']
    for width in (16,8):
        fmt=calibrate(model,x,split['train'],width,a.batch_size)
        fixed=FixedCNN(model,fmt)
        acc=accuracy(fixed,x,y,split['test'],a.batch_size)
        cfg['formats'][str(width)]=fmt; cfg['accuracy'][str(width)]=acc
        table.append(f'| signed fixed {width} | {round(acc*len(split["test"]))} / {len(split["test"])} | {acc:.4%} | {(acc-float_acc)*100:+.4f} |')
    table+=['','Q(W,I): signed total W bits; I includes sign; F=W-I.','',
            '| Width | Tensor | Weights (W,I,F) | Output (W,I,F) |', '|---|---|---|---|']
    for width in (16,8):
        fmt=cfg['formats'][str(width)]
        inp=fmt['input']; table.append(f'| {width} | input | — | ({inp["W"]},{inp["I"]},{inp["F"]}) |')
        for name in LAYERS:
            row=fmt['layers'][name]
            def q(f): return f'({f["W"]},{f["I"]},{f["F"]})'
            table.append(f'| {width} | {name} | {q(row["weight"])} | {q(row["output"])} |')
    text='\n'.join(table)+'\n'; print(text)
    (out/'quant_results.md').write_text(text); write_json(out/'quant_config.json',cfg)
if __name__=='__main__': main()
