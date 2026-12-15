# Open decisions for the first full draft (2026-12-15, deadline Thursday 2026-12-17)

Sections 4.5 (RQ4, LoRA / LwF) and 4.6 (RQ5, robustness and occlusion) are now part of the paper.
Each item below says who should decide and where it shows up in the paper.

## 1. Build and read the PDF — anyone
- The draft was not compiled yet (no LaTeX on Mateo's laptop or on the VM). Run `python scripts/paper_numbers.py && cd paper && latexmk -pdf main.tex`.
- Check the new figure `paper/figs/trust_patch.tex` (white circles on the attacked patch, legend width) and the two new tables `tab:adapt` and `tab:attack` (column widths).

## 2. Frozen control run for LoRA — Member 1 decides
- LoRA starts from the trained E5 model and trains 2,500 more steps; full fine-tuning trains a new head for 20,000 steps. So we cannot tell whether LoRA's small gains over the frozen model come from LoRA or just from 2,500 extra head steps.
- Fix: run E5 again with `init_from` = E5 checkpoint, `lora_rank: 0`, 2,500 steps, same everything else, for both encoders (about 1 h each on one L40S), then mask pooling (`scripts/e6_mask_pooling.py`).
- Paper: the row "frozen, +2,500" in `tab:adapt` is empty (`\res`) and there is a `\todo{run the frozen control}` in `paper/sec/4_5_adapt.tex`. If we do not run it, delete the row and keep the "Limits of the comparison" paragraph.

## 3. How was λ = 50 for LwF chosen? — Member 1
- `\todo{say how $\lambda$ was chosen}` in `paper/sec/4_5_adapt.tex`. If it was tried on val, the paper must say so (protocol rule 6).

## 4. Use of AI tools paragraph — everyone
- End of `paper/sec/5_conclusion.tex`. It names Gemini in Antigravity and Claude Code. Check that it matches what each of us used and what the course asks for.

## 5. Claims we deliberately left out — for information
- LwF "anchors text alignment": not supported, LoRA alone barely moves the features (original features in LoRA's masks give almost the same scores).
- Motorcycle "found %" differences between LoRA and LwF: few images, they go both ways.
- Hidden-class differences under attack (E15b): the bootstrap interval includes zero.
- One changed value of one colour channel (E15d): only a test, it does nothing; results kept in `results/E15d_s0.json`.
- Grad-CAM: diffuse maps, failed the shuffled-head check for one model; one sentence in 4.6 explains why we use occlusion instead.

## 6. Member 1's files on the VM — Member 1
- The LoRA code and results in `~/advanced` on the VM are now committed on branch `trustworthy`. They are still uncommitted files in the VM checkout, so `git pull` there will refuse to overwrite them: move or stash them first (`git stash -u`), then pull.
