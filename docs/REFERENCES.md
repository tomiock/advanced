# References

Verify the venue details before final citation (arXiv IDs are the stable handles).

## A. Encoders
1. Ranzinger et al. **C-RADIOv4 (Tech Report).** 2026. arXiv:2601.17237 — the candidate encoder; teachers SigLIP2-g-384, DINOv3-7B, SAM3. Weights: HF `nvidia/C-RADIOv4-SO400M`, `nvidia/C-RADIOv4-H`; code: github.com/NVlabs/RADIO.
2. Heinrich et al. **RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models.** CVPR 2025. arXiv:2412.07679 — resolution "mode switch" → fix and sweep resolution.
3. Ranzinger et al. **AM-RADIO: Agglomerative Vision Foundation Model – Reduce All Domains Into One.** CVPR 2024. arXiv:2312.06709 — original agglomerative distillation.
4. Tschannen et al. **SigLIP 2.** 2025. arXiv:2502.14786 — baseline encoder (SO400M/16) and text tower.
5. Zhai et al. **Sigmoid Loss for Language Image Pre-Training (SigLIP).** ICCV 2023. arXiv:2303.15343 — attention-pooling head explains weak patch–text alignment.
6. Siméoni et al. **DINOv3.** 2025. arXiv:2508.10104 — teacher and dense reference.
7. Carion et al. **SAM 3: Segment Anything with Concepts.** ICLR 2026. arXiv:2511.16719 — teacher; related open-vocab segmentation work.

## B. Adapter
8. Li et al. **Exploring Plain Vision Transformer Backbones for Object Detection (ViTDet).** ECCV 2022. arXiv:2203.16527 — simple feature pyramid.
9. Chen et al. **Vision Transformer Adapter for Dense Predictions.** ICLR 2023. arXiv:2205.08534 — adapter ablation.

## C. Head
10. Cheng et al. **Masked-attention Mask Transformer for Universal Image Segmentation (Mask2Former).** CVPR 2022. arXiv:2112.01527 — core head.
11. Li et al. **Mask DINO.** CVPR 2023. arXiv:2206.02777 — box head per query.
12. Carion et al. **End-to-End Object Detection with Transformers (DETR).** ECCV 2020. arXiv:2005.12872 — Hungarian matching, L1 + GIoU.

## D. Open vocabulary
13. Zou et al. **Generalized Decoding for Pixel, Image, and Language (X-Decoder).** CVPR 2023. arXiv:2212.11270 — text-embedding classifier.
14. Yu et al. **Convolutions Die Hard: Open-Vocabulary Segmentation with Single Frozen Convolutional CLIP (FC-CLIP).** NeurIPS 2023. arXiv:2308.02487 — mask-pooling classifier; frozen backbone.
15. Zang et al. **Open-Vocabulary DETR with Conditional Matching.** ECCV 2022. arXiv:2203.11876 — open-vocab detection with DETR.
16. Minderer et al. **Simple Open-Vocabulary Object Detection with Vision Transformers (OWL-ViT).** ECCV 2022. arXiv:2205.06230 — base/novel protocol.

## E. Multi-task learning
17. Vandenhende et al. **Multi-Task Learning for Dense Prediction Tasks: A Survey.** TPAMI 2021. arXiv:2004.13379 — Δ_MT.
18. Kendall et al. **Multi-Task Learning Using Uncertainty to Weigh Losses.** CVPR 2018. arXiv:1705.07115 — loss weighting.
19. Yu et al. **Gradient Surgery for Multi-Task Learning (PCGrad).** NeurIPS 2020. arXiv:2001.06782 — gradient-conflict analysis.
20. Hu et al. **LoRA.** ICLR 2022. arXiv:2106.09685 — optional PEFT regime.

## F. Dataset
21. Cordts et al. **The Cityscapes Dataset for Semantic Urban Scene Understanding.** CVPR 2016.
