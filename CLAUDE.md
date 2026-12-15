# Project: Vision foundation encoders as priors for multi-task open-vocabulary driving perception

College project, written up as a paper. **Question:** is C-RADIOv4 (agglomerative: distilled from SigLIP2, DINOv3 and SAM3) a better prior than SigLIP2 (contrastive) for joint semantic segmentation + object detection, closed- and open-vocabulary, on Cityscapes?

@docs/PLAN.md
@docs/DECISIONS.md
@docs/ARCHITECTURE.md

## Protocol rules (never break these; if one must change, record it in docs/DECISIONS.md first)
1. **Only the encoder varies.** Adapter, pixel decoder, query decoder, losses, schedule, augmentations and evaluation are identical for both encoders.
2. **Encoders are frozen** unless the experiment ID explicitly says fine-tuning (E8) or LoRA.
3. **Identical inputs:** both encoders are patch 16 and take 512×1024 → 32×64 = 2,048 tokens, so pixels and tokens both match (D10). Other sizes only in E9.
4. **Open-vocab:** novel-class pixels/instances are set to **ignore** (not background) during training. All 19 classes are evaluated at test time.
5. **3 seeds** for every main-table number; report mean ± std. Ablations may use 1 seed and must say so.
6. Report on Cityscapes **val** (500 images). Never tune on val numbers that go in the paper without saying so.
7. Every run is identified by its experiment ID (E0–E14, see docs/PLAN.md) + encoder + seed, e.g. `E4_cradiov4_s1`. Configs live in `configs/`, named the same way.

## Codebase conventions
- Base on the official Mask2Former repo (detectron2). It already supports Cityscapes semantic, instance and panoptic data.
- New code goes in `src/`: encoder wrappers (`encoders/`), simple feature pyramid (`adapters/`), box head + text classifier (`heads/`), mask-pooling classifier (`heads/`), Δ_MT and gradient-conflict analysis (`analysis/`).
- Encoder wrappers expose the same interface: `forward(images) -> {"res5": B×C×H/16×W/16}` plus, for open-vocab, `text_aligned_features(images)` and `encode_text(list[str])`.
- C-RADIOv4: load via torch.hub (`NVlabs/RADIO`, version `c-radio_v4-so400m`). The HuggingFace `AutoModel` version ships without adaptors, so it cannot do open-vocab. For text-aligned features apply the `siglip2-g` adaptor's **summary head to each patch**; its spatial output is not text-aligned (D13).
- SigLIP2: HuggingFace `google/siglip2-so400m-patch16-512`. Native text tower for the main setting; SigLIP2-g text tower + learned projection for the E7 control.
- For the training setup we use `pytorch lightning`.

## Machine
- Single node `cudahpc51`, direct access, **no SLURM**. Launch runs directly with `CUDA_VISIBLE_DEVICES=...` and log to `outputs/`.
- GPUs we use (indices with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, already set in the shell):
  - `2,3`: RTX PRO 6000 Blackwell Max-Q, 96 GB each
  - `4,5,6,7`: L40S, 48 GB each
- GPUs `0,1` (also Blackwell) are used by other people: never launch there. The node is shared, so check `nvidia-smi` before every launch.
- Prioritize using the Blackwell cards. We keep GBS equal by using GA, the MBS size needs to fit in the L40S 48GB cards.
- Do not mix GPU types within one run. Keep batch size and effective LR identical for both encoders whatever the GPU type.
- Env: `conda activate /data/151-2/users/tockier/envs/advanced` (torch 2.11 + cu130). Mask2Former's MSDeformAttn op must be compiled with a toolkit matching torch's CUDA: set `CUDA_HOME=/usr/local/cuda-13.0` for cu130 builds; the default `/usr/bin/nvcc` is 12.0 and too old.
- Data: Cityscapes at `/data/151-2/users/tockier/advanced/data/cityscapes` (outside the git repo), containing `leftImg8bit/` and `gtFine/`. Set `DETECTRON2_DATASETS=/data/151-2/users/tockier/advanced/data`.
- Weights: `/data/151-1` (default `HF_HOME`, conda envs) is full, so `source scripts/env.sh` before running anything: it points `HF_HOME`, `TORCH_HOME` and `DETECTRON2_DATASETS` at `/data/151-2/users/tockier/advanced/data`.
- Disk `/data/151-2` is nearly full (349 GB free on 2026-12-13): keep only the last checkpoint per run (it is the one we report, D14), and do not save frozen encoder weights in them.
- Logging: `TODO` (wandb project?)

## Paper
- `paper/main.tex` on the official CVPR 2027 template, sections in `paper/sec/`. Build: `cd paper && latexmk -pdf main.tex`.
- Section 4 is "Experiments": 4.1 setup, then one subsection per research question, opened by `\rqbox{n}{question}` and followed by the results that answer it: RQ1 frozen features (E1), RQ2 multi-task joint training (E2–E4), RQ3 open vocabulary (E5–E8), RQ4 adapting the encoder (E8, `E8lora`, `E8loralwf`), RQ5 robustness and occlusion (E15, E16). Do not mention RQs before that.
- **Every figure is drawn by LaTeX**, one file per figure in `paper/figs/`, shared look in `paper/figstyle.tex`. Python only exports data (`paper/data/`) and bare image panels (`paper/panels/`): `scripts/e1_figures.py`, `scripts/run_figures.py E4`, `scripts/dataset_stats.py`. No matplotlib.
- Plot style: boxed axes, `gray!20` grid, SigLIP2 = `cvprblue`, C-RADIOv4 = `okorange`, 0.9 pt lines with 1.2 pt dots, one shared legend below the plot, caption opens with the finding in bold. Check that the finding is true for all the data shown.
- Numbers are never typed by hand: `python scripts/paper_numbers.py` turns `results/` into `paper/numbers.tex`, and the text uses `\num{E4/siglip2/mIoU}`.
- Closed-vocabulary results come from E2–E4 (20,000 steps). The 1 h runs (P2–P4, P3box, P4box) and E14 (old box head, 20,000 steps) only serve as a comparison of box heads and schedules (D18, D20, D21). `scripts/joint_analysis.py` and `scripts/box_groups.py` explain the joint-training result.
- Writing style: full academic prose, as in the current text; match the paragraphs around an edit. (The short, direct sentences and many plots were for the first draft.) Few figures in the body, data plots in the appendix. Claim only what `results/` shows, and mark causes we did not test as likely.
