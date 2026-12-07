"""Shared data/model/numerics. No torchvision needed; CPU is the default."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
ALIASES = [['crazing','cr'], ['inclusion','in'], ['patches','patch','pa'],
           ['pitted_surface','pitted-surface','ps'], ['rolled-in_scale','rolled_in_scale','rs'],
           ['scratches','scratch','sc']]
LAYERS = ['conv1','conv2','conv3','fc']
STAGES = ['conv1_relu','pool1','conv2_relu','pool2','conv3_relu','pool3','logits']
SHAPES = [(8,64,64),(8,32,32),(16,32,32),(16,16,16),(32,16,16),(32,8,8),(6,)]

def class_id(path):
    # A class directory wins; otherwise accept the longest matching filename prefix.
    for part in reversed(path.parts[:-1]):
        for i, aliases in enumerate(ALIASES):
            if part.lower() in aliases:
                return i
    stem = path.stem.lower()
    for i, aliases in enumerate(ALIASES):
        if any(stem == a or stem.startswith(a+'_') for a in aliases):
            return i
    raise ValueError(f'Cannot identify class of {path}; use class directories or NEU prefixes.')

def load_images(root):
    root = Path(root).resolve()
    # WindowsPath sorts case-insensitively; sort on the POSIX string so order matches the Linux-built manifest.
    paths = sorted((p for p in root.rglob('*') if p.suffix.lower() in ('.bmp','.png','.jpg','.jpeg','.tif','.tiff')
                    and not any(x.startswith('.') for x in p.relative_to(root).parts)),
                   key=lambda p: p.relative_to(root).as_posix())
    if not paths:
        raise ValueError(f'No images in {root}')
    data, labels, names, hashes = [], [], [], []
    for p in paths:
        labels.append(class_id(p.relative_to(root)))
        with Image.open(p) as im:
            im = im.convert('L').resize((64,64), Image.Resampling.BILINEAR)
            data.append(np.array(im, dtype=np.float32)[None] / np.float32(255))
        names.append(p.relative_to(root).as_posix())
        hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
    counts = np.bincount(labels, minlength=6)
    if (counts < 2).any():
        raise ValueError(f'Need at least 2 images per class; counts={counts.tolist()}')
    return torch.from_numpy(np.stack(data)), torch.tensor(labels), names, hashes

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,8,3,padding=1)
        self.conv2 = nn.Conv2d(8,16,3,padding=1)
        self.conv3 = nn.Conv2d(16,32,3,padding=1)
        self.fc = nn.Linear(2048,6)
    def forward(self,x, trace=False):
        values = {}
        for i in range(1,4):
            x = F.relu(getattr(self,f'conv{i}')(x))
            values[f'conv{i}_relu'] = x
            x = F.max_pool2d(x,2)
            values[f'pool{i}'] = x
        x = self.fc(x.flatten(1))
        values['logits'] = x
        return values if trace else x

def restore(model_path, root):
    ckpt = torch.load(model_path, map_location='cpu', weights_only=True)
    model = CNN().eval()
    model.load_state_dict(ckpt['state_dict'])
    x,y,names,hashes = load_images(root)
    split = ckpt['split']
    if names != split['paths'] or hashes != split['sha256']:
        raise ValueError('Dataset differs from training manifest (paths or SHA256). Use the same dataset root.')
    return model, x, y, split

@torch.no_grad()
def accuracy(model,x,y,indices,batch=32):
    correct = 0
    for s in range(0,len(indices),batch):
        idx = indices[s:s+batch]
        correct += int((model(x[idx]).argmax(1) == y[idx]).sum())
    return correct / len(indices)

def qformat(max_abs, width):
    # Signed ap_fixed<W,I>: I includes the sign bit; F=W-I. Limit F>=0.
    integer = 1
    while integer < width and max_abs > ((1 << (width-1))-1) / (2.0 ** (width-integer)):
        integer += 1
    return {'W':width,'I':integer,'F':width-integer,'observed_max_abs':float(max_abs)}

def qcodes(x,fmt):
    # AP_RND: nearest with exact half ties toward +infinity, NOT torch.round (ties-to-even).
    return torch.floor(x.to(torch.float64) * (2.0 ** fmt['F']) + 0.5).clamp(
        -(1 << (fmt['W']-1)), (1 << (fmt['W']-1))-1)

@torch.no_grad()
def calibrate(model,x,indices,width,batch=32):
    maxima = {s:0.0 for s in STAGES}
    for start in range(0,len(indices),batch):
        for name,value in model(x[indices[start:start+batch]], trace=True).items():
            maxima[name] = max(maxima[name],float(value.abs().max()))
    cfg = {'input':qformat(float(x[indices].abs().max()),width),'layers':{}}
    for i,name in enumerate(LAYERS):
        mod = getattr(model,name)
        stage = f'{name}_relu' if name != 'fc' else 'logits'
        cfg['layers'][name] = {'weight':qformat(float(mod.weight.abs().max()),width),
                              'output':qformat(maxima[stage],width)}
    return cfg

class FixedCNN:
    """Integer-lattice simulation: exact int64-equivalent MACs using CPU float64 conv.

    Every multiplication/sum remains an integer with magnitude <2**53, checked
    conservatively. float64 therefore represents these integer sums exactly.
    Bias uses the accumulator's F_in+F_weight scale, NOT a narrowed W-bit bias.
    """
    def __init__(self,model,cfg):
        self.cfg = cfg
        self.params = {}
        input_f = cfg['input']['F']
        for name in LAYERS:
            layer = cfg['layers'][name]
            weight_f = layer['weight']['F']
            mod = getattr(model,name)
            w = qcodes(mod.weight.detach(),layer['weight'])
            b = torch.floor(mod.bias.detach().double() * 2.0**(input_f+weight_f) + .5)
            max_input = (1 << (cfg['input']['W']-1))
            bound = w[0].numel()*max_input*float(w.abs().max()) + float(b.abs().max())
            if bound >= 2**53:
                raise ValueError('Accumulator exceeds exact float64 simulation range.')
            self.params[name] = (w,b,input_f+weight_f)
            input_f = layer['output']['F']
    def __call__(self,x,trace=False):
        x = qcodes(x,self.cfg['input'])
        values = {}
        for name in LAYERS:
            w,b,acc_f = self.params[name]
            if name == 'fc':
                acc = F.linear(x.flatten(1),w,b)
            else:
                acc = F.conv2d(x,w,b,padding=1)
                acc = acc.clamp_min(0)
            fmt = self.cfg['layers'][name]['output']
            # Round once, only after the full dot product and bias (and ReLU).
            x = torch.floor(acc * 2.0**(fmt['F']-acc_f) + .5).clamp(
                -(1 << (fmt['W']-1)),(1 << (fmt['W']-1))-1)
            if name == 'fc':
                values['logits'] = x
            else:
                i = name[-1]
                values[name+'_relu'] = x
                x = F.max_pool2d(x,2)
                values['pool'+i] = x
        return values if trace else x

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2)+'\n')
