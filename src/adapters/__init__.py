"""ViTDet simple feature pyramid on top of a single stride-16 map."""
from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.backbone.vit import SimpleFeaturePyramid
from torch import nn


class _Input(Backbone):
    """Stands in for the backbone that SimpleFeaturePyramid expects to own."""

    def __init__(self, dim):
        super().__init__()
        self._out_features, self._out_feature_strides, self._out_feature_channels = ["res5"], {"res5": 16}, {"res5": dim}

    def forward(self, x):
        return {"res5": x}


class Pyramid(nn.Module):
    """B×C×H/16×W/16 -> {"res2".."res5"} at strides 4, 8, 16, 32."""

    def __init__(self, dim, out_dim=256):
        super().__init__()
        # Per-channel standardization: one C-RADIOv4 channel holds 43% of the feature energy (D14).
        self.norm = nn.BatchNorm2d(dim)
        self.pyramid = SimpleFeaturePyramid(_Input(dim), "res5", out_dim, (4.0, 2.0, 1.0, 0.5), norm="LN")
        self.output_shape = {f"res{i}": ShapeSpec(channels=out_dim, stride=2 ** i) for i in (2, 3, 4, 5)}

    def forward(self, x):
        return {k.replace("p", "res"): v for k, v in self.pyramid(self.norm(x)).items()}
