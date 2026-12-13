"""Mask2Former head where every query also predicts a box, with a linear or a text classifier."""
import math

import torch
import torch.nn.functional as F
from mask2former.modeling.pixel_decoder.msdeformattn import MSDeformAttnPixelDecoder
from mask2former.modeling.transformer_decoder.mask2former_transformer_decoder import (
    MLP, MultiScaleMaskedTransformerDecoder)
from torch import nn


class TextClassifier(nn.Module):
    """cos(W e_q, t_c) / τ, plus a learned no-object embedding.

    Always returns K+1 logits. While training, `hidden` (novel) classes get probability 0.
    """

    def __init__(self, dim, text, hidden=()):
        super().__init__()
        self.register_buffer("text", F.normalize(text, dim=-1))
        self.proj = nn.Linear(dim, text.shape[1])
        self.no_object = nn.Parameter(F.normalize(torch.randn(1, text.shape[1]), dim=-1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.hidden = list(hidden)

    def forward(self, x):
        t = torch.cat([self.text, F.normalize(self.no_object, dim=-1)])
        logits = self.log_scale.exp().clamp(max=100) * F.normalize(self.proj(x), dim=-1) @ t.T
        if self.training and self.hidden:
            logits[..., self.hidden] = -1e4
        return logits


class QueryDecoder(MultiScaleMaskedTransformerDecoder):
    """Official decoder + a box MLP per query (sigmoid cx, cy, w, h), at every layer."""

    def __init__(self, num_classes, num_queries=100, dim=256, layers=9, classifier=None):
        super().__init__(dim, num_classes=num_classes, hidden_dim=dim, num_queries=num_queries, nheads=8,
                         dim_feedforward=2048, dec_layers=layers, pre_norm=False, mask_dim=dim,
                         enforce_input_project=False)
        if classifier is not None:
            self.class_embed = classifier
        self.box_embed = MLP(dim, dim, 4, 3)

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        self._boxes.append(self.box_embed(self.decoder_norm(output).transpose(0, 1)).float().sigmoid())
        return super().forward_prediction_heads(output, mask_features, attn_mask_target_size)

    def forward(self, x, mask_features):
        self._boxes = []
        out = super().forward(x, mask_features)
        for o, boxes in zip(out["aux_outputs"] + [out], self._boxes):
            o["pred_boxes"] = boxes
        del self._boxes
        return out


class Head(nn.Module):
    """Pyramid features -> {"pred_logits", "pred_masks", "pred_boxes", "aux_outputs"}. Masks are stride 4."""

    def __init__(self, input_shape, num_classes, num_queries=100, classifier=None):
        super().__init__()
        self.pixel_decoder = MSDeformAttnPixelDecoder(
            input_shape, transformer_dropout=0.0, transformer_nheads=8, transformer_dim_feedforward=1024,
            transformer_enc_layers=6, conv_dim=256, mask_dim=256, norm="GN",
            transformer_in_features=["res3", "res4", "res5"], common_stride=4)
        self.decoder = QueryDecoder(num_classes, num_queries, classifier=classifier)

    def compilable(self):
        """Parts without data-dependent shapes or custom CUDA ops (deformable attention is one)."""
        d = self.decoder
        return [*d.transformer_cross_attention_layers, *d.transformer_self_attention_layers, *d.transformer_ffn_layers]

    def forward(self, features):
        mask_features, _, multi_scale = self.pixel_decoder.forward_features(features)
        return self.decoder(multi_scale, mask_features)
