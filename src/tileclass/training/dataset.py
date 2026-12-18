"""Training-time dataset + label-set utilities for `training/supervised.py`
(records come from `PooledAnnotations.tagged_items()`).
"""

import random
from collections import Counter

import numpy as np
from torch.utils.data import Dataset

from ..tile_container import container_and_cell, get_container
from .channels import DEFAULT_INPUT_CHANNELS, MASK_PLANE, resolve_tile_planes


class RandomGaussianNoise:
    def __init__(self, std=0.02, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, x):
        import torch

        if torch.rand(1) < self.p:
            return x + torch.randn_like(x) * self.std
        return x


class ClampTensor:
    def __init__(self, min_val=0.0, max_val=1.0):
        self.min_val = min_val
        self.max_val = max_val

    def __call__(self, x):
        import torch

        return torch.clamp(x, min=self.min_val, max=self.max_val)


class ClassificationTransform:
    """Light augmentation for supervised fine-tuning -- `train=False`
    (validation) is a no-op."""

    def __init__(self, train=True):
        self._train = train
        self._transform = None

    def _build(self):
        import torchvision.transforms.v2 as T

        return T.Compose(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                # Bilinear, not v2's default nearest: nearest-neighbour
                # resampling of a 64x64 tile makes jagged edges that can
                # merge or split small DAPI foci.
                T.RandomRotation(
                    degrees=45, interpolation=T.InterpolationMode.BILINEAR
                ),
                RandomGaussianNoise(std=0.02, p=0.5),
                ClampTensor(min_val=0.0, max_val=1.0),
            ]
        )

    def __call__(self, x):
        if not self._train:
            return x
        if self._transform is None:
            self._transform = self._build()
        return self._transform(x)


def load_crop_with_mask(path, input_channels=DEFAULT_INPUT_CHANNELS):
    """Read a float32 crop in [0, 1]: the selected intensity channels *unmasked*, then
    the mask as 0/1. For callers that need to move the mask around before
    applying it (VICReg's augmentation jitters it -- see
    `training.vicreg.VICRegAugmentation`); everything else wants
    `load_masked_crop`.

    `path` is a virtual `<fov_id>.tiles/<cell_id>` container
    reference (see `tile_container.py`)."""
    container_path, cell_id = container_and_cell(path)
    container = get_container(container_path)
    planes = resolve_tile_planes(container, container.entries[cell_id], input_channels)
    img = container.read(cell_id)
    # Containers packed from the old per-cell tifs store channel-last.
    if img.shape[-1] == 3 and "acquisition_channels" not in container.metadata:
        img = img.transpose(2, 0, 1)

    intensities = [img[plane] / 255.0 for plane in planes]
    valid = (img[MASK_PLANE] == 255).astype(np.float32)
    return np.stack([*intensities, valid], axis=0).astype(np.float32)


def load_masked_crop(path, input_channels=DEFAULT_INPUT_CHANNELS):
    """Read selected intensity planes as float32 in [0, 1], zeroing pixels
    outside the mask. Shared by
    `MaskedMicroscopyDataset`, `classifiers.yeast_efficientnet`, and
    (via `load_crop_with_mask`) `vicreg.TileViewPairDataset` so they can't
    silently diverge on how a crop is decoded."""
    crop = load_crop_with_mask(path, input_channels)
    return crop[:-1] * crop[-1:]


class MaskedMicroscopyDataset(Dataset):
    """Wraps `load_masked_crop` in the `Dataset` interface, optionally
    paired with per-item labels and a transform."""

    def __init__(self, file_paths, labels=None, transform=None, *, input_channels=DEFAULT_INPUT_CHANNELS):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.input_channels = input_channels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        import torch

        tensor_img = torch.from_numpy(load_masked_crop(self.file_paths[idx], self.input_channels))

        if self.transform:
            tensor_img = self.transform(tensor_img)

        if self.labels is not None:
            return tensor_img, self.labels[idx]
        return tensor_img


def stratified_split(labels, val_frac=0.2, seed=0):
    """Split indices into (train_idx, val_idx), splitting each class
    independently so rare classes still show up in both sets -- except a
    class with only one example, which goes entirely to train (one
    training example teaches the model a little; one validation-only
    example teaches nothing and just makes that class's reported val
    accuracy a coin flip). Early in an annotate-and-train loop, most
    classes will be exactly this rare."""
    rng = random.Random(seed)
    by_class = {}
    for idx, label in enumerate(labels):
        by_class.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    for idxs in by_class.values():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n_val = max(1, round(len(idxs) * val_frac)) if len(idxs) > 1 else 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return train_idx, val_idx


def class_weights(labels, num_classes):
    """Inverse-frequency weights for nn.CrossEntropyLoss(weight=...)."""
    import torch

    counts = Counter(labels)
    total = len(labels)
    return torch.tensor(
        [total / (num_classes * counts.get(c, 1)) for c in range(num_classes)],
        dtype=torch.float32,
    )
