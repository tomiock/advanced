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

## D4 — Token-matched inputs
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
