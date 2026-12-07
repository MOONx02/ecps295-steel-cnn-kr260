#!/usr/bin/env python3
"""Export typed C arrays and little-endian binary layer fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from common import restore, FixedCNN, LAYERS, STAGES, SHAPES, write_json

def array_text(a,kind):
    a=np.asarray(a)
    if a.ndim==1:
        vals=[(f'{float(v):.9e}f' if kind=='float' else str(int(v))) for v in a]
        return '{'+', '.join(vals)+'}'
    return '{\n'+',\n'.join(array_text(row,kind) for row in a)+'\n}'

def emit_array(handle,name,a,kind,external=False):
    a=np.asarray(a); dims=''.join(f'[{d}]' for d in a.shape)
    if external:
        handle.write(f'extern const {kind} {name}{dims};\n#ifdef CNN_DEFINE_WEIGHTS\n')
        handle.write(f'const {kind} {name}{dims} = {array_text(a,kind)};\n#endif\n')
    else:
        handle.write(f'static const {kind} {name}{dims} = {array_text(a,kind)};\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True); p.add_argument('--out',default='artifacts')
    p.add_argument('--count',type=int,default=12,help='Test fixtures, selected round-robin by class')
    p.add_argument('--header-count',type=int,default=2,help='First N fixtures embedded in golden.h')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    if a.count<1 or a.header_count<0: p.error('Invalid fixture count')
    out=Path(a.out); model,x,y,split=restore(out/'model.pt',a.data)
    cfg=json.loads((out/'quant_config.json').read_text())
    if cfg['model_sha256']!=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest():
        raise ValueError('quant_config.json belongs to another model; rerun quantize_eval.py')
    fixed={w:FixedCNN(model,cfg['formats'][str(w)]) for w in (16,8)}
    dest=out/'export'; dest.mkdir(exist_ok=True)
    with (dest/'weights.h').open('w') as h:
        h.write('/* Generated. Values are signed integer codes, not dequantized floats. */\n#ifndef WEIGHTS_H\n#define WEIGHTS_H\n#include <stdint.h>\n')
        for w in (16,8):
            inp=cfg['formats'][str(w)]['input']
            h.write(f'#define INPUT_Q{w}_F {inp["F"]}\n#define INPUT_Q{w}_I {inp["I"]}\n')
            in_f=inp['F']
            for name in LAYERS:
                layer=cfg['formats'][str(w)]['layers'][name]
                for tensor,key in (('W','weight'),('OUT','output')):
                    f=layer[key]
                    h.write(f'#define {name.upper()}_Q{w}_{tensor}_F {f["F"]}\n#define {name.upper()}_Q{w}_{tensor}_I {f["I"]}\n')
                h.write(f'#define {name.upper()}_Q{w}_BIAS_F {in_f+layer["weight"]["F"]}\n')
                in_f=layer['output']['F']
        for name in LAYERS:
            mod=getattr(model,name)
            emit_array(h,name+'_w_f',mod.weight.detach().numpy(),'float',True)
            emit_array(h,name+'_b_f',mod.bias.detach().numpy(),'float',True)
            for w in (16,8):
                weights,bias,_=fixed[w].params[name]
                emit_array(h,f'{name}_w_q{w}',weights.numpy(),f'int{w}_t',True)
                emit_array(h,f'{name}_b_q{w}',bias.numpy(),'int64_t',True)
        h.write('#endif\n')
    (dest/'weights.c').write_text('#define CNN_DEFINE_WEIGHTS\n#include "weights.h"\n')
    groups=[[i for i in split['test'] if int(y[i])==c] for c in range(6)]
    order=[g[j] for j in range(max(map(len,groups))) for g in groups if j<len(g)][:a.count]
    manifest={'class_order':split['classes'],'stages':dict(zip(STAGES,SHAPES)),
              'endian':'little','flatten':'C,H,W contiguous; fc input c*64+y*8+x',
              'sample_count':len(order),'samples':[]}
    header=(dest/'golden.h').open('w')
    header.write('#ifndef GOLDEN_H\n#define GOLDEN_H\n#include <stdint.h>\n/* Optional fixtures; include only in a testbench that uses them. */\n')
    scores={'float':0,'16':0,'8':0}
    with torch.no_grad():
        for sample,idx in enumerate(order):
            prefix=f'sample_{sample:03d}'
            image=x[idx:idx+1]
            image.numpy().astype('<f4').tofile(dest/f'{prefix}_input_f32.bin')
            traces={'float':model(image,trace=True),
                    '16':fixed[16](image,trace=True),'8':fixed[8](image,trace=True)}
            row={'id':sample,'dataset_index':idx,'path':split['paths'][idx],
                 'label':int(y[idx]),'predictions':{}}
            if sample<a.header_count:
                emit_array(header,f'{prefix}_input_f32',image[0].numpy(),'float')
            for mode,trace in traces.items():
                tag={'float':'f32','16':'q16','8':'q8'}[mode]
                dtype={'float':'<f4','16':'<i2','8':'i1'}[mode]
                ctype={'float':'float','16':'int16_t','8':'int8_t'}[mode]
                for stage,value in trace.items():
                    data=value[0].numpy()
                    data.astype(dtype).tofile(dest/f'{prefix}_{stage}_{tag}.bin')
                    if sample<a.header_count:
                        emit_array(header,f'{prefix}_{stage}_{tag}',data,ctype)
                pred=int(trace['logits'].argmax(1))
                row['predictions'][mode]=pred
                scores[mode]+=int(pred==row['label'])
            manifest['samples'].append(row)
    header.write('#endif\n'); header.close()
    write_json(dest/'manifest.json',manifest)
    write_json(dest/'quant_config.json',cfg)
    # Compact metadata for the C runner: id, true label, float pred, q16 pred.
    with (dest/'samples.txt').open('w') as f:
        for row in manifest['samples']:
            f.write(f'{row["id"]} {row["label"]} {row["predictions"]["float"]} {row["predictions"]["16"]}\n')
    scores={k:{'correct':v,'total':len(order),'accuracy':v/len(order)} for k,v in scores.items()}
    write_json(dest/'sample_accuracy.json',scores)
    (dest/'README.md').write_text('''# Export contract (send this entire directory to Lindsay)\n\n- Class indices 0..5: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.\n- Input: grayscale bilinear-resized 64x64, pixel/255, shape [1][64][64]. No mean subtraction.\n- Conv cross-correlation (do not reverse kernel): w[out][in][ky][kx], 3x3, stride 1, zero pad 1; bias[out].\n- Float weights `_f`; signed integer codes `_q16`/`_q8`. FC w[6][2048], bias[6].\n- Features [channel][y][x], x fastest; flatten after pool3 is c*64+y*8+x.\n- Each conv -> bias -> ReLU -> activation quantization -> maxpool2x2 stride2. Pool does not change Q format. FC -> bias -> quantization; NO softmax/ReLU after FC. Argmax of logits gives class.\n- Binaries have NO header: little-endian IEEE float32 (`_f32`), signed int16 (`_q16`), signed int8 (`_q8`). Read counts from manifest.json. Q binaries contain integer CODES; real value = code * 2^-F. Stage outputs are after ReLU, after pool, and final logits.\n- weights.h declares arrays; compile weights.c exactly ONCE for definitions. golden.h embeds the first fixtures for an HLS C testbench; don't include it in production.\n- Q(W,I) means signed total W bits, I INCLUDES sign, F=W-I. `*_W_F/I`, `*_OUT_F/I`, `INPUT_Q*_F/I`, and `*_BIAS_F` macros specify scales. Width is in the Q16/Q8 name.\n- Round-nearest AP_RND: floor(real*2^F + 0.5), half ties toward positive infinity (NOT ties-to-even). Saturate signed to [-2^(W-1), 2^(W-1)-1] (AP_SAT). These are NOT the defaults of ap_fixed: specify AP_RND, AP_SAT explicitly.\n- Weights are quantized once. Bias is an int64 code with fractional bits F_input+F_weight, rounded but not narrowed to W bits. Full dot product sums integer products plus bias in signed int64, with NO per-MAC rounding/saturation. ReLU in accumulator domain. Requantize ONCE to output F with AP_RND and AP_SAT. Use a sufficiently wide ap_fixed accumulator (at least 64 total bits with F_input+F_weight fractional bits) or ap_int<64>; don't assign every partial sum back to a narrow activation type.\n- Pooling copies integer codes exactly. Input is quantized before conv1. Zero padding is integer zero.\n- Calibration uses only unaugmented TRAINING images. quant_config.json binds this export to model.pt by SHA256. Do not mix exports from different runs. No test-set scale fitting.\n- Simulation uses CPU float64 operations on integer codes with a conservative <2^53 MAC bound; these sums are exact integers. C uses int64 MACs and bit-exact integer rounding. This is a full-precision-accumulator fixed-point model, not per-operation narrow ap_fixed arithmetic.\n''')
    print(f'Exported {len(order)} held-out images to {dest}; sample accuracies: {scores}')
if __name__=='__main__': main()
