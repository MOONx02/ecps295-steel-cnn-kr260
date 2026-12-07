| Mode | Test correct / total | Accuracy | Change vs float (pp) |
|---|---:|---:|---:|
| float32 | 344 / 360 | 95.5556% | 0 |
| signed fixed 16 | 344 / 360 | 95.5556% | +0.0000 |
| signed fixed 8 | 326 / 360 | 90.5556% | -5.0000 |

Q(W,I): signed total W bits; I includes sign; F=W-I.

| Width | Tensor | Weights (W,I,F) | Output (W,I,F) |
|---|---|---|---|
| 16 | input | — | (16,2,14) |
| 16 | conv1 | (16,1,15) | (16,1,15) |
| 16 | conv2 | (16,1,15) | (16,1,15) |
| 16 | conv3 | (16,1,15) | (16,3,13) |
| 16 | fc | (16,1,15) | (16,7,9) |
| 8 | input | — | (8,2,6) |
| 8 | conv1 | (8,1,7) | (8,2,6) |
| 8 | conv2 | (8,1,7) | (8,1,7) |
| 8 | conv3 | (8,1,7) | (8,3,5) |
| 8 | fc | (8,1,7) | (8,7,1) |
