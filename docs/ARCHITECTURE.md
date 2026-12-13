# Architecture

```
image ─► encoder (frozen) ─► simple feature pyramid ─► Mask2Former pixel decoder ─► masked-attn query decoder (N queries)
                │                (strides 4/8/16/32)                                    │
                │                                                                       ├─► mask   (BCE + Dice)
                │                                                                       ├─► box    (L1 + GIoU)
                │                                                                       └─► embedding e_q ─► cos(W e_q, t_c)/τ ─┐
                │                                                                                                                ├─► geometric ensemble ─► class
                └─► text-aligned spatial features F ─► mask-pool(F, M_q) ─► cos(·, t_c)/τ  (training-free, FC-CLIP) ────────────┘
text prompts ─► frozen text encoder ─► t_c
```

## Component → change → reference

| Component | Baseline | Change | Ref |
|---|---|---|---|
| Backbone | — | SigLIP2-SO400M **or** C-RADIOv4-SO400M, frozen | [1], [4] |
| Adapter | — | Simple feature pyramid (deconv ×2 for s4/s8, identity s16, maxpool s32) | [8] |
| Pixel decoder | Mask2Former MSDeformAttn | unchanged | [10] |
| Query decoder | masked-attention transformer | + box per query: box around its mask + MLP correction (D20) | [10], [11] |
| Classifier | fixed K-way linear | text-embedding cosine | [13] |
| Extra classifier | — | mask-pooled frozen features vs text, ensembled | [14] |
| Losses | CE + BCE/Dice | + L1/GIoU; optional uncertainty weighting | [12], [18] |
| Evaluation | mIoU, AP | + base/novel split, Δ_MT, gradient cosine | [16], [17], [19] |

## Encoder details
- **C-RADIOv4-SO400M** (412M, patch 16). Spatial features from the backbone for the dense head. For open-vocab use the `siglip2-g` adaptor: its summary head applied to each patch, plus its text encoder (D13). Teachers: SigLIP2-g-384, DINOv3-7B, SAM3.
- **SigLIP2-SO400M** (~400M, patch 16, `siglip2-so400m-patch16-512`). Last-layer patch tokens for the dense head. For open-vocab, its attention-pooling head applied to each patch alone; native text tower (D13).
- **DINOv3 ViT-L/16** (optional reference, closed-vocab only).

## References
See docs/REFERENCES.md (numbering matches).
