# Decision log

Why things are the way they are. Add an entry before changing any protocol rule.

## D1 — Compare C-RADIOv4 against SigLIP2 only (main), DINOv3 as optional reference
- Same size class (~400M) and similar ViT architecture → clean one-to-one comparison.
- C-RADIOv4's teachers are SigLIP2-g-384, DINOv3-7B and SAM3, so this is "student vs one of its teachers".
- The result is fairly predictable (contrastive encoders have weak dense features). The contribution is **where** and **by how much** C-RADIOv4 wins: thin/small classes, multi-task gain Δ_MT, region-level text alignment for open-vocab.
- DINOv3 ViT-L (E11) answers "is C-RADIOv4 good, or is SigLIP2 just bad at dense?".

## D2 — No SAM-generated labels
- An earlier plan used SAM to pseudo-label segmentation. Dropped: SAM3 is a teacher of C-RADIOv4, so SAM-made labels would favour it (circularity). Cityscapes has real masks.

## D3 — Cityscapes only (for now)
- Small (2,975 train) → fast iteration, 3 seeds affordable.
- Downsides accepted: detection only on 8 thing classes; traffic lights/signs are *stuff* (no detection of them); tiny open-vocab split; AP_S noisy.
- Expansion path: evaluate the same checkpoints zero-shot on Mapillary Vistas v1.2 or BDD100K (no retraining). Vistas has traffic lights/signs as instances.

## D4 — Token-matched inputs (superseded by D10, except the resolution note)
- Patch sizes differ (14 vs 16). Main setting matches token count: SigLIP2 448×896, C-RADIOv4 512×1024 → 2,048 tokens each. Matched pixels is an ablation.
- RADIOv2.5 documented resolution-dependent feature "mode switch" in earlier RADIO models → fix resolution per setting; sweep it explicitly (E9).

## D5 — Simple feature pyramid (ViTDet) as the main adapter
- Light and adds no convolutional prior, so encoder differences stay visible. ViT-Adapter adds a conv spatial branch that can compensate for a weak backbone → ablation only (E10).

## D6 — Shared Mask2Former decoder for segmentation + detection
- Each query predicts mask + box (Mask DINO style) + class. One query set → natural multi-task sharing.
- Losses: class CE (or text-cosine CE), mask BCE + Dice, box L1 + GIoU; Hungarian matching uses all three.

## D7 — Open-vocab via text-embedding classifier + FC-CLIP mask pooling
- Fixed classifier replaced by cosine(query embedding, text embedding)/τ (X-Decoder).
- Training-free second classifier: pool frozen text-aligned backbone features inside each predicted mask (FC-CLIP), combine geometrically.
- Hypothesis: C-RADIOv4's siglip2-g adaptor gives text-aligned *spatial* features; SigLIP2's patch tokens are only weakly aligned (alignment learned through the attention-pooling head) → C-RADIOv4 should benefit more from mask pooling.
- Frozen encoder for open-vocab results: fine-tuning damages text alignment (FC-CLIP finding). E8 measures this.

## D8 — Text-encoder confound
- SigLIP2-SO400M uses its own text tower; C-RADIOv4 is aligned to SigLIP2-g's text space. Main setting: native towers. Control (E7): SigLIP2-SO400M with SigLIP2-g text + learned linear projection trained on base classes only.

## D9 — Novel-class pixels are ignored, not background
- Otherwise the model learns to suppress novel classes and novel-class numbers collapse.
- Prompt template is fixed (or one fixed ensemble) and identical for both encoders.

## D10 — SigLIP2 patch 16 instead of patch 14 (2026-12-13, supersedes D4)
- `google/siglip2-so400m-patch16-512` exists, so both encoders can take the same 512×1024 input and give the same 2,048 tokens. This removes the pixel-vs-token trade-off and the matched-pixel ablation.
- Same parameter class and same stride (16) everywhere, so the adapter is literally identical for both.
- SigLIP2's 32×32 position grid is interpolated to 32×64; C-RADIOv4 handles non-square inputs natively. E9 sweeps both encoders.

## D11 — Targets for joint segmentation + detection (accepted 2026-12-13)
- One query set with panoptic-style targets: one segment per *stuff* class present, one per *thing* instance. Group regions (e.g. `cargroup`) are not instances: ignored in the mask, box and no-object losses.
- Box loss and box matching cost apply to thing targets only; they are zero for stuff targets.
- mIoU uses Mask2Former's semantic inference (sum over queries of class prob × mask), which needs no instance merging. AP uses the predicted box, scored by class prob, things only.
- Single-task references for Δ_MT, same head and schedule:
  - E2 (segmentation only): same targets, box loss and box cost off.
  - E3 (detection only): thing targets only, no stuff. Mask loss **stays on** for things, because masked attention needs predicted masks. So "detection only" means "no stuff supervision", not "no masks". The paper must say this.
- Rejected for E3: no mask loss, attention restricted to the predicted box. Purer, but a different decoder, so Δ_MT would mix multi-task effects with architecture effects.

## D12 — Novel objects and the no-object loss (accepted 2026-12-13)
- D9 sets novel pixels to ignore, but that only covers the mask loss. Mask2Former also trains every unmatched query towards "no object", so a query that correctly finds a held-out motorcycle is still punished, and novel AP collapses anyway.
- Fix: drop an unmatched query from the classification loss when ≥ 50% of its predicted mask lies on ignored pixels (novel classes, void, group regions). Applied in every decoder layer, for both encoders.
- Mask losses sample points on non-ignored pixels only.
- Train-time classifier contains base-class text embeddings only; all 19 are used at test time.
- The same rule runs in closed-vocab experiments, where it only affects void and group regions, so the head stays identical.

## D13 — How text-aligned patch features are computed (2026-12-13, corrects D7)
- D7 assumed the spatial output of C-RADIOv4's `siglip2-g` adaptor is text-aligned. It is not: it imitates SigLIP2-g *patch tokens*, which come before SigLIP's attention-pooling head.
- Zero-shot patch–text mIoU (19 classes) on 300 **train** images (val untouched), prompt "a photo of a {}.":

| Encoder | Patch features | mIoU |
|---|---|---|
| SigLIP2 | raw patch tokens | 1.2 |
| SigLIP2 | attention-pooling head applied to each patch alone | **18.5** |
| C-RADIOv4 | adaptor spatial output | 0.9 |
| C-RADIOv4 | adaptor spatial output + SigLIP2-g attention-pooling head | 26.8 |
| C-RADIOv4 | adaptor summary head applied to each patch | **37.0** |

- Use the bold rows in E1, E5, E6 and E7. Fixed template: "a photo of a {}." Against the bare class name it gives 37.0 vs 30.9 for C-RADIOv4 and 18.5 vs 18.6 for SigLIP2.
- Caveat: two usable routes were tried for C-RADIOv4 and one for SigLIP2. The gap holds for either C-RADIOv4 route.
