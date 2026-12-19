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

## D14 — Training setup details (2026-12-13)
- **Adapter input norm:** BatchNorm per channel before the pyramid, for both encoders. In C-RADIOv4 one channel holds 43% of the feature energy (SigLIP2: 8%), which would dominate the first layer. E1 uses the same norm.
- **Labels:** always from the shipped `*_instanceIds.png`. Train IDs regenerated by `cityscapesscripts` with a recent Pillow differ on 0.4% of pixels, all on class borders (E1 effect: 0.04 mIoU).
- **Augmentation:** random scale 1–2× of 512×1024, crop, flip, color jitter. Mask2Former uses 0.5–2× of 1024×2048 with the same crop; ours is centred on the evaluation scale, which is the whole image at 512×1024.
- **Batch:** micro-batch 8 × accumulation 2 = 16 everywhere (20 GB, fits L40S). The micro-batch is fixed too, because mask and box losses are normalized per micro-batch.
- **Speed:** bf16 AMP, `torch.compile` on encoder, adapter and decoder layers, channels-last adapter, all matching costs moved to the CPU in one transfer. 0.56 s per micro-batch on L40S, 21–24% faster than before, with unchanged losses. Deformable attention (custom CUDA op) and the criterion (variable object counts) stay uncompiled.
- **Reported checkpoint:** the last one. Picking the best on val would be tuning on val (rule 6).

## D15 — Schedule, seeds and the box head (2026-12-13)
- **Compute:** one run = one L40S for at most 8 h. Measured: 1.3 s per step plus 37 s per evaluation. That gives **20,000 steps** (108 epochs) with an evaluation every 2,500 steps. All of E2–E5 and E7 use this schedule.
- Mask2Former trains for 90,000 steps on Cityscapes. Our scores will be below published ones; both encoders get the same short schedule.
- **Seeds:** every experiment runs once with seed 0 first. Seeds 1 and 2 are added at the end of the project (`scripts/new_seed.sh`). Until then every number is marked "one seed" (rule 5 applies to the final paper). The seed fixes initialization, data order and augmentation. Two runs with the same seed still differ slightly (loss 157.35 vs 157.34 after 20 steps), because some GPU operations are not deterministic.
- **Provenance:** `results/<run>.json` stores the config, seed, git commit and package versions; `outputs/<run>/code.tgz` stores the exact code.
- **Box head kept as in D6/D11** (replaced by D20). In E0 boxes learn slowly (AP 11 / 23 / 59 at steps 500 / 1,000 / 1,500 on 16 memorised images). Tried: start each box from the query's own mask. At step 1,000 AP went from 23.0 to 39.8 for C-RADIOv4 but from 22.8 to 9.5 for SigLIP2. Rejected, because it helps one encoder and hurts the other. Judged on 16 **train** images, so val was not used.
- **Gradient conflict (E4):** every 100 steps, cosine between the gradients of the class, mask and box losses on the adapter and pixel decoder.

## D16 — Boxes that start from the query's own mask: test and results (2026-12-13, adopted in D20)
- The 1 h pilots reach only 6–9 box AP. Fixing one error at a time on 300 **train** images (joint pilots, SigLIP2 / C-RADIOv4): as trained 7.9 / 10.3; duplicates removed 8.5 / 11.0; near-exact box positions 30.5 / 32.9; boxes taken from the predicted masks + NMS 13.0 / 16.4. So imprecise boxes cost the most, not duplicates.
- Pilot `P3box`: `box_from_mask: true`, box = box around the query's own mask + predicted correction. Same idea as the variant rejected in D15, but that test used 16 memorised images; this one uses the full training set.
- Rule, fixed before the result: adopt only if **both** encoders clearly beat P3 (6.0 / 8.3 AP on val; below 1 AP counts as noise). This uses val scores, so the paper must say so (rule 6).
- **Result (detection only, val, seed 0):** AP 6.0 to 10.8 for SigLIP2 and 8.3 to 11.7 for C-RADIOv4. Both pass the rule. Not free: AP50 falls from 22.9 to 21.8 for C-RADIOv4, and person AP falls for both (4.7 to 3.4 and 5.7 to 2.5). The gain sits in bus, truck and train. C-RADIOv4's lead shrinks from 2.4 to 0.9 AP. Adopted in D20.

## D17 — Hidden classes and two extra words (2026-12-13)
- **Split kept:** motorcycle, train, traffic light, terrain. It was written down at the start of the project, before any score, but without a reason. What speaks for it: two thing and two stuff classes; each has a similar class that stays visible (bicycle, bus, traffic sign, vegetation); together only about 1.7% of the labelled training pixels.
- **Weak points, to state in the paper:** val has only 23 trains, so half of novel AP is noisy. Terrain is an unusual word for grass and soil (zero-shot IoU below 1 for both encoders). We keep it because it tests exactly that, and dropping it after seeing its score would be choosing by result.
- No standard base/novel split of Cityscapes found. GOSS (arXiv:2203.12116) hides car, truck and bus; optional second split.
- **Extra words (E12):** used only at test time. Both lie in regions that are already ignored in training, so no training change. Never *labelled* in training; not "never seen", because the encoders probably met them in pretraining.
  - **Trash can, measured:** varies in place, size and look. Cityscapes outlines many of them as `static` or `dynamic`; a person sorts the outlines without seeing predictions.
  - **Mercedes-Benz logo, showcase only:** the hood star is part of `ego vehicle` and sits in two fixed positions in all of val, so it is one object seen 500 times.
- Check on 150 **train** images with frozen features (`scripts/star_check.py`): the best patch for "Mercedes-Benz logo" lies on the star in 8% (SigLIP2) and 99% (C-RADIOv4) of images. But the spot also attracts other words for C-RADIOv4 (banana 35%, BMW logo 80%), so the star needs control words. On the star itself, "Mercedes-Benz logo" is the best of 8 phrases for both encoders.

## D18 — The 1 h runs are the paper's closed-vocabulary results for now (2026-12-13, ended by D21)
- P2, P3box and P4box (2,400 steps, 13 epochs, seed 0) stand in for E2, E3 and E4 in the paper. P3 and P4 have the original box head and stay as a comparison (D20). Section 4.1 states this schedule. The main runs (20,000 steps, D15) come later and replace them.
- **Never a mix:** `scripts/paper_numbers.py` uses them until all six main runs exist, then switches all numbers, the schedule in the text and the figures at once. Δ_MT from runs with different schedules would be meaningless.
- When the main runs are done: `python scripts/run_figures.py E4`, `python scripts/joint_analysis.py E2 E4`, `python scripts/paper_numbers.py`, then re-read every sentence of Section 4.3, the abstract and the conclusion. The numbers update by themselves, the claims do not.
- Result with the original box head (replaced, see D19/D20): joint training costs both encoders about 6.6 mIoU, mostly on train, bus and truck. Detection is unchanged within noise. Without these three classes SigLIP2 loses 2.7 and C-RADIOv4 1.1 mIoU.

## D19 — Less box loss in joint training (2026-12-13, rejected)
- Problem: joint training costs about 6.6 mIoU (D18). In the last third of the short runs the class loss is about 50% higher than with segmentation only, the mask BCE only 11% (SigLIP2) and 2% (C-RADIOv4). So the models outline well and name badly.
- Likely cause: mean gradient norm on adapter + pixel decoder, steps 1,600–2,400, class / mask / box: 17 / 38 / 68 (SigLIP2) and 14 / 43 / 75 (C-RADIOv4). The box loss pushes 4–5 times harder than the class loss. Not the cause, as far as we can tell: the box cost in the matching. It changes the matched query for 41% / 36% of the things, but random point sampling alone changes 35%.
- Test, joint, 2,400 steps, both encoders: `P4box` (mask-started boxes, D16) against `P4boxw` (the same with `box_weight: 0.2`). 0.2 brings the box gradient to the level of the class gradient. It comes from these training gradients, not from trying values on val.
- Rule, fixed before the result: adopt the weight only if it raises mIoU by more than 1 for **both** encoders and costs neither more than 1 AP. This uses val scores, so the paper must say so (rule 6).
- **Result: the weight fails the rule.** `P4boxw` against `P4box`: mIoU 69.6 to 70.0 (SigLIP2) and 75.6 to 74.2 (C-RADIOv4); AP 12.7 to 12.8 and 16.2 to 15.2. The setting was removed from the code again; the exact code of these runs is in `outputs/P4boxw_*/code.tgz`.
- **Mask-started boxes alone remove the problem.** mIoU is back at the level of segmentation only (69.6 against 70.1, 75.6 against 75.6). The box gradient falls from 68 to 4 and from 75 to 5. This fits the explanation above: the old box head had to learn positions from scratch, and that took over the shared layers.
- **This changes the answer to RQ2.** The loss of 6.6 mIoU in D18 and in Section 4.3 comes from the old box head, not from joint training as such.

## D20 — Boxes that start from the query's own mask (opened and accepted 2026-12-13)
- **Status: accepted.** `box_from_mask: true` is the default, for both encoders. This changes the box head of D6/D11/D15. Test and numbers: D16.
- **Condition:** adopt if it improves the overall metric, that is box AP averaged over all 8 thing classes. Not every single class has to improve.
- **For, detection only (val, seed 0):** AP 6.0 to 10.8 (SigLIP2) and 8.3 to 11.7 (C-RADIOv4).
- **Against:**
  - Person AP falls for both (4.7 to 3.4, 5.7 to 2.5), bicycle (4.1 to 2.9, 5.2 to 4.8), rider and AP_S slightly, and car for C-RADIOv4 (18.3 to 17.2). Better on 5 of 8 classes for SigLIP2 and 4 of 8 for C-RADIOv4. With box positions corrected on train images, person AP still falls (29 to 18, 33 to 16), so fewer people are found at all. Cause: see the visual check.
  - The average counts all classes the same, so 23 trains weigh as much as 3,395 persons. The gain sits in bus, truck and train.
  - C-RADIOv4's lead shrinks from 2.4 to 0.9 AP, so the choice of box head affects the answer to the main question. The paper must name the head and report both.
- **Joint pilots (val, seed 0), `P4box` against P4:** AP 6.1 to 12.7 (SigLIP2) and 9.1 to 16.2 (C-RADIOv4); mIoU 63.5 to 69.6 and 69.0 to 75.6. Person AP rises here (4.0 to 5.7, 5.5 to 7.8). Only bicycle AP of C-RADIOv4 falls (6.8 to 6.1). C-RADIOv4 leads by 3.4 AP and 5.9 mIoU. Against their own single-task runs (P2, `P3box`), joint training now keeps segmentation and raises AP.
- **What follows:** use it for both encoders in every run with boxes (E3, E4, E5, E7, E8), replace P3 and P4 in the paper by the new runs, update Figure 1 and Section 3, and say that it was chosen on val (rule 6). E2 is not affected.
- **Decision: adopted (2026-12-13).** Review note: "check visual results on images already in the paper". Done on the four validation images of the paper, old and new head side by side:
  - Better: single and parked cars get one tight box instead of a pile of shifted ones. Segmentation looks the same or slightly cleaner.
  - Worse: in the crowd (image 2) boxes take in several people, and for C-RADIOv4 a few boxes stretch to stray mask pixels far away.
  - Measured on 298 **train** images (`scripts/box_groups.py`): with either head about 20% of the person masks cover two or more people. The old head corrected that, the new one copies it. Person boxes with two or more people: 5% to 25% (SigLIP2) and 5% to 34% (C-RADIOv4) in detection only, 6% to 22% and 6% to 18% in joint training. True boxes: 7%.
  - Whether longer training separates people better: yes, see D21.

## D21 — Main runs done: two findings of the short runs do not last (2026-12-14)
- E2, E3, E4 and E14 finished (20,000 steps, seed 0, same frozen code). They replace the short runs in the paper (D18).

| Val, seed 0 | SigLIP2 | C-RADIOv4 |
|---|---|---|
| E2 segmentation only, mIoU | 74.8 | 78.5 |
| E3 detection only, AP | 28.6 | 31.3 |
| E4 joint, mIoU / AP | 74.3 / 27.3 | 78.5 / 31.1 |
| E14 joint, old box head, mIoU / AP | 74.0 / 24.8 | 78.2 / 28.6 |

- **Joint training does not improve detection.** AP change +1.9 / +4.5 after 2,400 steps, -1.3 / -0.2 after 20,000. Δ_MT -2.6 / -0.4. Whether SigLIP2 really loses more needs more seeds.
- **The old box head hardly costs segmentation in the end.** mIoU change -6.7 / -6.6 after 2,400 steps, -0.8 / -0.3 after 20,000. This corrects D19 and D20: the loss was slow learning, not a lasting effect. The box gradient stays 3 to 5 times the class gradient in E14, so that imbalance alone does not decide the final score.
- **Mask-started boxes stay (D20):** +2.5 AP for both encoders, better person AP. Worse on AP_S (4.5 against 5.1, 4.8 against 6.2).
- **Crowds:** person boxes over two or more people fall from 22% / 18% to 10% / 9% in joint training (true boxes: 7%).
- Consequence: do not draw conclusions about joint training from short runs. No detection-only run with the old head at 20,000 steps, so no Δ_MT for it.

## D22 — Full fine-tuning: settings and compute (2026-12-14)
- **What is trained:** everything that computes the encoder's patch features. The layers that map patches into text space and the text encoder stay frozen.
- **Learning rate:** layer-wise decay 0.8 (last block 8e-5, head 1e-4), as EoMT on Cityscapes (arXiv 2503.19108); the method follows BEiT. The encoder's rate rises linearly over the first 500 steps, because the head starts from random weights. EoMT instead keeps the encoder frozen for its first 500 steps.
- **Micro-batch 16 x 1 on the 96 GB cards**, global batch 16 as everywhere else. C-RADIOv4 fine-tuning runs out of memory on a 48 GB L40S even with micro-batch 8. With 16 it peaks at 92 GiB during start-up and then needs about 77 GiB. Not faster than 8 x 2 (1.25 s per step).
- **Limit:** E4, E5 and P8 use 8 x 2. With 16 x 1, batch normalization and the loss averages see 16 images instead of 8. Effect not measured; say so next to the frozen vs. fine-tuned table.
- **GPUs 0 and 1** are used for the two `E8closed` runs only (SigLIP2 on 0, C-RADIOv4 on 1), as approved exceptions to the rule in CLAUDE.md.
- **Short run P8** (C-RADIOv4, closed vocabulary, 2,400 steps, 8 x 2, val, seed 0) against `P4box`: mIoU 75.6 to 78.7, AP 16.2 to 20.6. It matches E4's mIoU (78.5) but not its AP (31.1). Short runs can mislead (D21), so the 20,000-step runs decide.
- **Closed vocabulary, 20,000 steps** (val, seed 0, E4 against `E8closed`), mIoU / AP: SigLIP2 74.3 / 27.3 to 78.6 / 29.3, C-RADIOv4 78.5 / 31.1 to 80.9 / 32.2. Frozen C-RADIOv4 matches fine-tuned SigLIP2.
- **Compute** (`scripts/count_flops.py`): probe 6.6, frozen 969, fine-tuned 2,474 PFLOPs per run. Frozen and fine-tuned runs have equal steps, not equal compute.

## D23 — Mask pooling (E6): settings and first open-vocabulary results (2026-12-14)
- **Settings:** FC-CLIP's geometric ensemble with its published weights (pooled classifier: 0.4 for trained, 0.8 for hidden classes), logit scale 100, not tuned on val. Same for both encoders.
- **Change from FC-CLIP:** a patch counts by the share of it that the mask covers, not all or nothing, so that masks smaller than a patch are not lost.
- `scripts/e6_mask_pooling.py` scores E5 (`results/E6_*`) and E8 checkpoints (`results/E6ft_*`). `scripts/novel_masks.py` measures whether hidden classes are found at all.

| Val, seed 0, query + pooling | base mIoU | novel mIoU | motorcycle IoU | base AP | novel AP |
|---|---|---|---|---|---|
| SigLIP2 frozen | 76.1 | 12.0 | 47.1 | 30.8 | 3.6 |
| C-RADIOv4 frozen | 79.7 | 16.2 | 60.1 | 34.6 | 7.1 |
| SigLIP2 fine-tuned | 79.3 | 10.8 | 8.7 | 30.3 | 1.5 |
| C-RADIOv4 fine-tuned | 81.3 | 2.4 | 7.8 | 33.2 | 0.9 |

- The query classifier alone gives 0.0 IoU on all hidden classes in all four runs: motorcycle is called bicycle, train is called bus. Checked that this is not a bug.
- Traffic light and terrain have almost no masks, so pooling cannot recover them. "Found" asks for one query that covers all objects of the class in an image, which is strict for traffic lights.
- **Fine-tuning costs open vocabulary in two ways:** fewer hidden objects get a mask (motorcycle 57% to 39%, 63% to 37% of images), and the features drift from the text (original features in the same masks: 20.5 and 28.1 IoU). Exception: train rises to 34.6 IoU for SigLIP2 (23 objects in val, do not rely on it).

## D24 — LoRA, adversarial attacks and occlusion (added 2026-12-15, recorded after the runs)
- Mateo ran these on the UAB VM (one L40S) and committed them on branch `trustworthy`; they were recorded here after the runs, not before.
- **LoRA (`E8lora`, `E8loralwf`):** rank 8, α=16, on q/k/v/out of SigLIP2 and qkv/proj of C-RADIOv4 (2.0M and 1.5M parameters). Starts from the E5 checkpoint (`init_from`) and trains 2,500 steps with the head, same LR and hidden classes. The adaptor head, the attention-pooling head and both text encoders stay frozen. LwF: λ·(1 − cos) between the text-aligned features with and without LoRA, λ=50. How λ was chosen is not known; the paper states only the value. Frozen control `E8frozen` (`lora_rank: 0`, same 2,500 steps from E5, run here on 2026-12-19, L40S): base mIoU 76.2 / 79.8 and base AP 31.4 / 34.9 (E5: 76.1 / 79.7, 30.8 / 34.6; LoRA: 78.0 / 80.3, 32.7 / 36.2), so LoRA's gain on seen classes is mostly real. Motorcycle also rises without LoRA (53.5 / 61.2 against LoRA 50.3 / 62.4); novel AP is higher with LoRA (5.6 / 8.4 against 3.0 / 5.5). Mask-pooling results: `results/E6_E8frozen_*`.
- **Attacks (E15):** E4 checkpoints, val images 0, 5, 10, ... (100), loss = cross-entropy on the semantic map, full precision (bf16 gradients of SigLIP2 too noisy). PGD 10 steps of ε/4 with random start. ε applies to [0,1] pixels before each encoder's normalization. Encoders compared by the share of clean mIoU kept, with 95% bootstrap intervals over images. `scripts/eval_adversarial.py`, `scripts/trust_numbers.py` → `results/trustworthy.json`.
- **Occlusion (E16):** E5 and E8 checkpoints, the 93 val images with a motorcycle. `scripts/eval_occlusion.py`. Grad-CAM was tried and dropped (diffuse maps, failed the shuffled-head check for one model).
- **Results (val, seed 0):** LoRA keeps motorcycle (50.3 and 62.4 IoU against 47.1 and 60.1 frozen); LwF adds nothing. PGD at ε=1/255 roughly halves the mIoU of both; C-RADIOv4 keeps a clearly larger share only against FGSM ε≤2 and PGD ε=1. One attacked patch: SigLIP2 72.6 → 61.8, C-RADIOv4 77.4 → 77.1. Both rely on the object under occlusion; no test of a difference between encoders.
