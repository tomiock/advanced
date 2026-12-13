# Project: Vision foundation encoders as priors for multi-task open-vocabulary driving perception

College project, written up as a paper. **Question:** is C-RADIOv4 (agglomerative: distilled from SigLIP2, DINOv3 and SAM3) a better prior than SigLIP2 (contrastive) for joint semantic segmentation + object detection, closed- and open-vocabulary, on Cityscapes?

@docs/PLAN.md
@docs/DECISIONS.md
@docs/ARCHITECTURE.md

## Protocol rules (never break these; if one must change, record it in docs/DECISIONS.md first)
1. **Only the encoder varies.** Adapter, pixel decoder, query decoder, losses, schedule, augmentations and evaluation are identical for both encoders.
2. **Encoders are frozen** unless the experiment ID explicitly says fine-tuning (E8) or LoRA.
3. **Token-matched inputs:** SigLIP2-SO400M/14 at 448×896, C-RADIOv4-SO400M/16 at 512×1024 → both 32×64 = 2,048 tokens. Matched-pixel (both 512×1024) is an ablation only.
4. **Open-vocab:** novel-class pixels/instances are set to **ignore** (not background) during training. All 19 classes are evaluated at test time.
5. **3 seeds** for every main-table number; report mean ± std. Ablations may use 1 seed and must say so.
6. Report on Cityscapes **val** (500 images). Never tune on val numbers that go in the paper without saying so.
7. Every run is identified by its experiment ID (E0–E11, see docs/PLAN.md) + encoder + seed, e.g. `E4_cradiov4_s1`. Configs live in `configs/`, named the same way.

## Codebase conventions
- Base on the official Mask2Former repo (detectron2). It already supports Cityscapes semantic, instance and panoptic data.
- New code goes in `src/`: encoder wrappers (`encoders/`), simple feature pyramid (`adapters/`), box head + text classifier (`heads/`), mask-pooling classifier (`heads/`), Δ_MT and gradient-conflict analysis (`analysis/`).
- Encoder wrappers expose the same interface: `forward(images) -> {"res5": B×C×H/16×W/16}` plus, for open-vocab, `text_aligned_features(images)` and `encode_text(list[str])`.
- C-RADIOv4: load via torch.hub / HuggingFace `nvidia/C-RADIOv4-SO400M`. Use the `siglip2-g` adaptor for text-aligned spatial features and text encoding.
- SigLIP2: HuggingFace `google/siglip2-so400m-patch14-*`. Native text tower for the main setting; SigLIP2-g text tower + learned projection for the E7 control.

## Cluster (FILL IN)
- Scheduler: SLURM, partition `TODO`, account `TODO`
- GPUs: `TODO` (type × count per node)
- Env: `conda activate TODO`
- Data: Cityscapes at `TODO/cityscapes` (`DETECTRON2_DATASETS` must point to its parent)
- Logging: `TODO` (wandb project?)

## Paper
LaTeX skeleton in `paper/main.tex`. Results tables use `\res` placeholders; fill them from `results/` and never by hand-copying unrounded numbers.
