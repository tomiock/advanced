"""Cityscapes constants and a minimal loader (19 train IDs, 255 = ignore)."""
import os
from glob import glob

import numpy as np
import torch
from PIL import Image

CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
THIN = ["pole", "traffic light", "traffic sign", "fence", "rider", "bicycle", "motorcycle"]
LARGE = ["road", "building", "sky", "vegetation"]
THINGS = CLASSES[11:]
NOVEL = ["motorcycle", "train", "traffic light", "terrain"]
IGNORE = 255


def files(split):
    root = os.path.join(os.environ["DETECTRON2_DATASETS"], "cityscapes")
    images = sorted(glob(f"{root}/leftImg8bit/{split}/*/*_leftImg8bit.png"))
    assert len(images) == {"train": 2975, "val": 500}[split], f"{split}: found {len(images)} images under {root}"
    labels = [p.replace("/leftImg8bit/", "/gtFine/").replace("_leftImg8bit.png", "_gtFine_labelTrainIds.png")
              for p in images]
    return list(zip(images, labels))


class Cityscapes(torch.utils.data.Dataset):
    """Whole images resized to image_size; labels resized (nearest) to label_size, or full size if None."""

    def __init__(self, split, image_size=(512, 1024), label_size=None):
        self.files, self.image_size, self.label_size = files(split), image_size, label_size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image, label = self.files[i]
        h, w = self.image_size
        image = Image.open(image).convert("RGB").resize((w, h), Image.BICUBIC)
        label = Image.open(label)
        if self.label_size:
            label = label.resize(self.label_size[::-1], Image.NEAREST)
        return (torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255,
                torch.from_numpy(np.array(label)).long())


def miou(conf):
    """conf: 19×19 confusion matrix, rows = ground truth. Returns percentages."""
    conf = conf.double()
    union = conf.sum(0) + conf.sum(1) - conf.diag()
    iou = 100 * conf.diag() / union  # nan when a class appears in neither
    group = lambda names: iou[[CLASSES.index(n) for n in names]].nanmean().item()
    return {"mIoU": iou.nanmean().item(), "mIoU_thin": group(THIN), "mIoU_large": group(LARGE),
            "IoU": dict(zip(CLASSES, iou.tolist()))}


def update_confusion(conf, pred, label):
    keep = label != IGNORE
    conf += torch.bincount(label[keep] * 19 + pred[keep], minlength=361).view(19, 19)


if __name__ == "__main__":
    conf = torch.zeros(19, 19, dtype=torch.long)
    update_confusion(conf, torch.tensor([0, 0, 1, 5]), torch.tensor([0, 1, 1, IGNORE]))
    m = miou(conf)  # road 1/2, sidewalk 1/2, ignored pixel not counted
    assert abs(m["IoU"]["road"] - 50) < 1e-9 and abs(m["mIoU"] - 50) < 1e-9 and conf.sum() == 3
    print("ok")
