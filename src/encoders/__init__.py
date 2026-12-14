"""Frozen encoder wrappers with one shared interface.

images: float RGB in [0, 1], B×3×H×W, H and W multiples of 16. Each wrapper applies its own normalization.
    enc(images)                       -> {"res5": B×C×H/16×W/16}
    enc.align(res5)                   -> B×D×H/16×W/16, in the space of encode_text (not normalized)
    enc.text_aligned_features(images) -> align(enc(images)["res5"])
    enc.encode_text(list[str])        -> K×D, L2-normalized
"""
import re
import string

import torch
import torch.nn.functional as F
from torch import nn

# Pinned: torch.hub runs code from this repo.
RADIO_REPO = "NVlabs/RADIO:4ffaf15d0ff48197c194e306772bdb5fb92db230"
SIGLIP2 = "google/siglip2-so400m-patch16-512"
SIGLIP2_G = "google/siglip2-giant-opt-patch16-384"


def canonicalize(text):
    """SigLIP2 was trained on lowercase text without punctuation. Applied to both encoders."""
    return " ".join(text.replace("_", " ").translate(str.maketrans("", "", string.punctuation)).lower().split())


class Encoder(nn.Module):
    stride = 16

    def _freeze(self):
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)  # stays in eval mode inside a model that is training

    def unfreeze(self):
        """Full fine-tuning (E8) of everything that computes res5. The layers behind align and encode_text stay frozen."""
        for n, p in self.named_parameters():
            p.requires_grad_(n.startswith(("radio.", "vision.")) and not n.startswith("vision.head."))

    @staticmethod
    def depth(name, blocks=27):
        """Position of a parameter for the layer-wise learning rate: 0 = embeddings, 1-27 = blocks, 28 = final norm."""
        m = re.search(r"\.(?:blocks|layers)\.(\d+)\.", name)
        return int(m[1]) + 1 if m else blocks + 1 if "post_layernorm" in name else 0

    def text_aligned_features(self, images):
        return self.align(self(images)["res5"])

    @torch.no_grad()
    def encode_text(self, texts):
        tok = self.tokenizer([canonicalize(t) for t in texts], padding="max_length", max_length=64,
                             truncation=True, return_tensors="pt")
        ids = tok["input_ids"].to(next(self.text_model.parameters()).device)
        # No attention mask: SigLIP is trained attending to the padding.
        return F.normalize(self.text_model(input_ids=ids).pooler_output.float(), dim=-1)


class SigLIP2(Encoder):
    def __init__(self):
        super().__init__()
        from transformers import AutoTokenizer, SiglipModel
        model = SiglipModel.from_pretrained(SIGLIP2, dtype=torch.float32)
        self.vision, self.text_model = model.vision_model, model.text_model
        self.tokenizer = AutoTokenizer.from_pretrained(SIGLIP2)
        self.dim = self.text_dim = model.config.vision_config.hidden_size
        self._freeze()

    def forward(self, images):
        h, w = images.shape[-2] // 16, images.shape[-1] // 16
        x = self.vision(pixel_values=(images - 0.5) / 0.5, interpolate_pos_encoding=True).last_hidden_state
        return {"res5": x.transpose(1, 2).unflatten(2, (h, w))}

    def align(self, res5):
        """Attention-pooling head applied to each patch alone, which maps it into the image-text space."""
        b, c, h, w = res5.shape
        x = self.vision.head(res5.flatten(2).transpose(1, 2).reshape(b * h * w, 1, c))
        return x.view(b, h, w, -1).permute(0, 3, 1, 2)


class CRADIOv4(Encoder):
    def __init__(self):
        super().__init__()
        self.radio = torch.hub.load(RADIO_REPO, "radio_model", version="c-radio_v4-so400m",
                                    adaptor_names="siglip2-g", trust_repo=True, skip_validation=True)
        # Detach the adaptor so the backbone forward does not run it every time.
        self.adaptor = self.radio.adaptors.pop("siglip2-g")
        self.text_model = self.adaptor.text_model
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(SIGLIP2_G)
        self.dim = self.radio.embed_dim
        self.text_dim = self.text_model.config.projection_size
        self._freeze()

    def forward(self, images):
        return {"res5": self.radio(images, feature_fmt="NCHW").features}

    def align(self, res5):
        """Adaptor's summary head applied to each patch. NOT feat_mlp: that one imitates SigLIP2-g patch
        tokens, which are not in text space (D13)."""
        x = self.adaptor.head_mlp(res5.flatten(2).transpose(1, 2).float())
        return x.transpose(1, 2).unflatten(2, res5.shape[-2:])


ENCODERS = {"siglip2": SigLIP2, "cradiov4": CRADIOv4}


def build_encoder(name):
    return ENCODERS[name]()


if __name__ == "__main__":  # shape, text and memory check on random input
    for name in ENCODERS:
        enc = build_encoder(name).cuda()
        x = torch.rand(2, 3, 512, 1024, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            f = enc(x)["res5"]
            a = enc.align(f)
        t = enc.encode_text(["a photo of a road.", "a photo of a car."])
        assert f.shape == (2, enc.dim, 32, 64), f.shape
        assert a.shape == (2, enc.text_dim, 32, 64), a.shape
        assert t.shape == (2, enc.text_dim), t.shape
        assert f.isfinite().all() and a.isfinite().all() and t.isfinite().all()
        assert not any(p.requires_grad for p in enc.parameters())
        vis = sum(p.numel() for n, p in enc.named_parameters() if "text_model" not in n and "adaptor" not in n)
        print(f"{name}: dim={enc.dim} text_dim={enc.text_dim} vision={vis/1e6:.0f}M "
              f"peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
        del enc
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
