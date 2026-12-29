"""Data loading, normalization and augmentation (MONAI), re-implementing nnU-Net's default 2D augmentation
(nnUNetTrainer.get_training_transforms) with MONAI's built-in transforms.

Normalization:
  'zscore'   per-image z-score, as nnU-Net's ZScoreNormalization for this dataset (standard U-Net, 1 channel)
  'imagenet' scale to [0, 1], repeat to 3 channels, ImageNet mean/std (models with pretrained encoders)

Differences from nnU-Net's augmentation, where MONAI has no equivalent:
  - no "simulate low resolution" transform;
  - Gaussian noise with a fixed standard deviation, not nnU-Net's uniformly sampled variance;
  - nnU-Net's contrast and two gamma transforms are replaced by two RandAdjustContrastd calls
    (with and without image inversion).
"""
import math

import torch
from monai.transforms import (
    Compose,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    RandAdjustContrastd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotated,
    RandScaleIntensityd,
    RandZoomd,
    RepeatChanneld,
    ScaleIntensityRanged,
    SpatialPadd,
)

PATCH_SIZE = (512, 512)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_and_type():
    # reverse_indexing=False keeps the (row, column) order of the PNG, as PIL and numpy read it.
    # allow_missing_keys: images without labels (test and new images) use the same pipeline.
    return [
        LoadImaged(keys=['image', 'label'], reader='PILReader', ensure_channel_first=True,
                   allow_missing_keys=True, reverse_indexing=False),
        EnsureTyped(keys=['image'], dtype=torch.float32),
        EnsureTyped(keys=['label'], dtype=torch.long, allow_missing_keys=True),
    ]


def _normalize(mode):
    if mode == 'zscore':
        return [NormalizeIntensityd(keys=['image'], nonzero=False, channel_wise=True)]
    if mode == 'imagenet':
        return [
            ScaleIntensityRanged(keys=['image'], a_min=0, a_max=255, b_min=0.0, b_max=1.0, clip=True),
            RepeatChanneld(keys=['image'], repeats=3),
            NormalizeIntensityd(keys=['image'], subtrahend=list(IMAGENET_MEAN), divisor=list(IMAGENET_STD),
                                channel_wise=True),
        ]
    raise ValueError(f'unknown normalization {mode!r}')


def _pad():
    # images smaller than the 512x512 patch are reflect-padded (the dataset images are already 512x512)
    return [SpatialPadd(keys=['image', 'label'], spatial_size=PATCH_SIZE, mode='reflect', allow_missing_keys=True)]


def _augmentations():
    return [
        RandRotated(keys=['image', 'label'], range_x=math.pi, prob=0.2,      # full +/-180 degree rotation
                    mode=('bilinear', 'nearest'), padding_mode=('reflection', 'reflection'), allow_missing_keys=True),
        RandZoomd(keys=['image', 'label'], min_zoom=0.7, max_zoom=1.4, prob=0.2,
                  mode=('bilinear', 'nearest'), allow_missing_keys=True),
        RandGaussianNoised(keys=['image'], prob=0.1, mean=0.0, std=0.1),
        RandGaussianSmoothd(keys=['image'], sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), prob=0.2),
        RandScaleIntensityd(keys=['image'], factors=0.25, prob=0.15),
        RandAdjustContrastd(keys=['image'], gamma=(0.7, 1.5), invert_image=True, retain_stats=True, prob=0.1),
        RandAdjustContrastd(keys=['image'], gamma=(0.7, 1.5), invert_image=False, retain_stats=True, prob=0.3),
        RandFlipd(keys=['image', 'label'], spatial_axis=0, prob=0.5, allow_missing_keys=True),
        RandFlipd(keys=['image', 'label'], spatial_axis=1, prob=0.5, allow_missing_keys=True),
    ]


def _finalize():
    return [
        EnsureTyped(keys=['image'], dtype=torch.float32),
        EnsureTyped(keys=['label'], dtype=torch.long, allow_missing_keys=True),
    ]


def get_train_transforms(normalization):
    return Compose(_load_and_type() + _normalize(normalization) + _pad() + _augmentations() + _finalize())


def get_val_transforms(normalization):
    return Compose(_load_and_type() + _normalize(normalization) + _pad() + _finalize())
