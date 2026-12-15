# Experiment plan

Encoders: **SigLIP2-SO400M/16** vs **C-RADIOv4-SO400M/16**. Dataset: **Cityscapes** (gtFine, 2,975 train / 500 val).
Defaults unless stated: simple feature pyramid + Mask2Former + box head, frozen encoder, 512×1024 input for both encoders, same 20,000-step schedule (D15), 3 seeds (seed 0 first, seeds 1–2 at the end).

| ID | Status | Experiment | What varies | Runs | Feeds |
|---|---|---|---|---|---|
| E0 | [x] | Pipeline sanity: overfit a small subset; check losses, matching, eval | — | 1–2 | internal |
| E1 | [x] seed 0 | Training-free probing: linear seg probe, PCA maps, zero-shot text–patch seg | encoder | 2 + probes | Fig. 1, Table S1 |
| E2 | [x] seed 0 | Closed-vocab **segmentation only** | encoder | 6 | Δ_MT reference |
| E3 | [x] seed 0 | Closed-vocab **detection only** (thing targets only, mask loss kept, D11) | encoder | 6 | Δ_MT reference |
| E4 | [x] seed 0 | Closed-vocab **multi-task** (seg + det); log task gradients | encoder | 6 | Table 1, Δ_MT, Fig. 2 |
| E5 | [x] seed 0 | Open-vocab multi-task, query-embedding classifier, train on base classes | encoder | 6 | Table 2 |
| E6 | [x] seed 0 (D23), also on E8 | + FC-CLIP mask pooling (training-free, evaluate E5 checkpoints) | classifier | 0 | Table 2 |
| E7 | [ ] | Text-encoder control: SigLIP2-SO400M + SigLIP2-g text + learned projection | text tower | 3 | Table 2 |
| E8 | [x] seed 0 (D22, D23) | Full fine-tuning (layer-wise LR decay), multi-task: open-vocab (`E8`, against E5) and closed-vocab (`E8closed`, against E4) | regime | 4 (1 seed) | Table 3 |
| E9 | [ ] | Resolution sweep: both encoders at 384×768 and 768×1536 (512×1024 reused from E4) | input size | 4 (1 seed) | Fig. 3 |
| E10 | [ ] | Adapter ablation: ViT-Adapter instead of simple feature pyramid | adapter | 2 (1 seed) | Table S2 |
| E12 | [ ] | Two extra words on E5/E6 checkpoints: **trash can** (measured) and **Mercedes-Benz logo** (showcase), D17 | words at test time | 0 | Table 2, figure |
| E11 | [ ] | *(optional)* DINOv3 ViT-L/16 reference, closed-vocab multi-task | encoder | 3 | Table 1 extra row |
| E13 | [ ] | Spatial limits with stride-4 trained head: border-distance & object-height curves on E2/P2 checkpoints, plus pixel-level mask comparison against the stride-32 probe | output stride / head | 0 | Spatial-limits figure |
| E14 | [x] seed 0 (D21) | E4 with the original box head, 20,000 steps: does the box head still decide whether joint training hurts segmentation? (D20) | box head | 2 (1 seed) | Box head table |
| E8lora | [x] seed 0 (D24) | LoRA r=8 on all attention projections, from the E5 checkpoint, 2,500 more steps, open-vocab; `E8loralwf` adds LwF (λ=50). Frozen control (`lora_rank: 0`, same 2,500 steps) still to run | regime | 4 (+2 control) | Table 6 |
| E15 | [x] seed 0 (D24) | Adversarial attacks on E4 checkpoints, every 5th val image: noise, FGSM, PGD at ε=1,2,4/255, one 16×16 patch, transfer between encoders | attack | 0 | Table 7, Fig. 5 |
| E16 | [x] seed 0 (D24) | Occlusion on E5/E8 checkpoints: grey out motorcycles (16 px margin) or everything else, motorcycle recall | occlusion | 0 | Sec. 4.6 |

Total ≈ 45 runs; core set (E0–E6) ≈ 25.

## Priorities
- **Must (makes the paper):** E0–E6.
- **Should (makes it convincing):** E7, E9, E8, E12, E13.
- **Nice:** E10, E11.

## Order
1. E0 → E1 (cheap; if C-RADIOv4 doesn't clearly win the linear probe, rethink before spending compute).
2. E2, E3, E4 in parallel.
3. E5 → E6 → E12 (E12 needs the trash can labels, about 1 h by hand, any time before E6 is done).
4. E7, E9, then E8 if budget allows.

## Metrics
- Segmentation: mIoU (19 classes), mIoU on thin classes {pole, traffic light, traffic sign, fence, rider, bicycle, motorcycle}, mIoU on large classes {road, building, sky, vegetation}; optional PQ.
- Detection: COCO-style box AP on the 8 thing classes, AP_S, per-class AP (AP_S is noisy on Cityscapes val).
- Multi-task: Δ_MT = (1/T) Σ_t (M_t^MT − M_t^ST) / M_t^ST × 100.
- Open-vocab: base / novel AP and mIoU, harmonic mean H.
- Gradient conflict: cosine similarity of seg and det gradients on shared trainable parameters (adapter / pixel decoder), logged during E4.

## Open-vocab split
Novel = {motorcycle, train, traffic light, terrain}. Fixed before any score existed; reasons and weak points in D17. Report every novel class separately. Optionally repeat with the GOSS split {car, truck, bus} (2 runs).

## E12: extra words (D17)
- [ ] Decide what counts as a trash can (proposal: street bins and wheelie bins; recycling containers = unsure).
- [ ] Click-to-label page, local to the server: shows each val `static`/`dynamic` outline ≥ 64 px high (about 2,340), answer *trash can / not / unsure*. No model predictions shown.
- [ ] Label val by hand (about 1 h).
- [ ] Star masks from the `ego vehicle` label (no labeling).
- [ ] Evaluate both words on the E5/E6 checkpoints, with control words for the star. The 19-class scores stay separate.
