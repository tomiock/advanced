# Agglomerative or contrastive? Vision foundation encoders as priors for multi-task open-vocabulary driving perception

Controlled comparison of **C-RADIOv4-SO400M** (agglomerative; distilled from SigLIP2, DINOv3, SAM3) and **SigLIP2-SO400M** (contrastive) as frozen priors for joint semantic segmentation + object detection on **Cityscapes**, in closed- and open-vocabulary settings, with an identical Mask2Former-based head.

- Plan and experiment list: [`docs/PLAN.md`](docs/PLAN.md)
- Design decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- References: [`docs/REFERENCES.md`](docs/REFERENCES.md)
- Paper draft: [`paper/main.tex`](paper/main.tex)

## Layout
```
configs/   one config per run: <EXP>_<encoder>_s<seed>.yaml
src/       encoders/, adapters/, heads/, analysis/
scripts/   launch scripts (direct, no SLURM)
results/   metrics JSON per run (source of truth for the paper tables)
paper/     LaTeX
docs/      plan, decisions, architecture, references
```
