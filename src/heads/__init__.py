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


def mask_boxes(logits, trim=0.01):
    """Box (cx, cy, w, h in [0, 1]) around each predicted mask. B×Q×H×W -> B×Q×4.

    Cuts 1% of the mask's mass on each side, so that one stray pixel does not blow up the box. Queries with an
    empty mask get a centered half-size box: a whole-image box would saturate the sigmoid and stop learning.
    """
    p = logits.float().sigmoid()
    p = p * (p > 0.5)
    area = p.sum((2, 3))
    low, high = [], []
    for other, n in ((2, p.shape[3]), (3, p.shape[2])):  # x: sum over rows, y: sum over columns
        mass = (p.sum(other) / area.clamp(min=1e-6)[..., None]).cumsum(-1)
        low.append((mass > trim).float().argmax(-1) / n)  # first pixel past the cut
        high.append(((mass >= 1 - trim).float().argmax(-1) + 1) / n)
    low, high = torch.stack(low, -1), torch.stack(high, -1)
    return torch.where(area[..., None] > 0, torch.cat([(low + high) / 2, high - low], -1), 0.5)


class QueryDecoder(MultiScaleMaskedTransformerDecoder):
    """Official decoder + a box MLP per query (sigmoid cx, cy, w, h), at every layer.

    box_from_mask: the MLP predicts a correction to the box around the query's own mask.
    """

    def __init__(self, num_classes, num_queries=100, dim=256, layers=9, classifier=None, box_from_mask=False):
        super().__init__(dim, num_classes=num_classes, hidden_dim=dim, num_queries=num_queries, nheads=8,
                         dim_feedforward=2048, dec_layers=layers, pre_norm=False, mask_dim=dim,
                         enforce_input_project=False)
        if classifier is not None:
            self.class_embed = classifier
        self.box_embed = MLP(dim, dim, 4, 3)
        self.box_from_mask = box_from_mask
        if box_from_mask:  # start exactly at the mask's box
            nn.init.zeros_(self.box_embed.layers[-1].weight)
            nn.init.zeros_(self.box_embed.layers[-1].bias)

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        classes, masks, attn_mask = super().forward_prediction_heads(output, mask_features, attn_mask_target_size)
        boxes = self.box_embed(self.decoder_norm(output).transpose(0, 1)).float()
        if self.box_from_mask:
            boxes = boxes + torch.logit(mask_boxes(masks.detach()), eps=0.005)
        self._boxes.append(boxes.sigmoid())
        return classes, masks, attn_mask

    def forward(self, x, mask_features):
        self._boxes = []
        out = super().forward(x, mask_features)
        for o, boxes in zip(out["aux_outputs"] + [out], self._boxes):
            o["pred_boxes"] = boxes
        del self._boxes
        return out


class Head(nn.Module):
    """Pyramid features -> {"pred_logits", "pred_masks", "pred_boxes", "aux_outputs"}. Masks are stride 4."""

    def __init__(self, input_shape, num_classes, num_queries=100, classifier=None, box_from_mask=False):
        super().__init__()
        self.pixel_decoder = MSDeformAttnPixelDecoder(
            input_shape, transformer_dropout=0.0, transformer_nheads=8, transformer_dim_feedforward=1024,
            transformer_enc_layers=6, conv_dim=256, mask_dim=256, norm="GN",
            transformer_in_features=["res3", "res4", "res5"], common_stride=4)
        self.decoder = QueryDecoder(num_classes, num_queries, classifier=classifier, box_from_mask=box_from_mask)

    def compilable(self):
        """Parts without data-dependent shapes or custom CUDA ops (deformable attention is one)."""
        d = self.decoder
        return [*d.transformer_cross_attention_layers, *d.transformer_self_attention_layers, *d.transformer_ffn_layers]

    def forward(self, features):
        mask_features, _, multi_scale = self.pixel_decoder.forward_features(features)
        return self.decoder(multi_scale, mask_features)


if __name__ == "__main__":
    m = torch.full((1, 2, 128, 256), -10.0)
    m[0, 0, 20:60, 100:180] = 10  # a filled rectangle with a stray pixel, and an empty mask
    m[0, 0, 0, 0] = 10
    want = torch.tensor([[140 / 256, 40 / 128, 80 / 256, 40 / 128], [0.5] * 4])
    assert torch.allclose(mask_boxes(m)[0], want, atol=1 / 128), mask_boxes(m)
    print("ok")
