"""Prediction as in nnU-Net: sliding window (one 512x512 window for 512x512 images), mirror test-time
augmentation over the 4 flip combinations, and softmax averaging over the fold models."""
import torch
from monai.inferers import SlidingWindowInferer

FLIP_AXES = [None, (2,), (3,), (2, 3)]   # (H, W) dimensions of a (B, C, H, W) tensor


def build_inferer(patch_size=(512, 512)):
    return SlidingWindowInferer(roi_size=patch_size, sw_batch_size=1, overlap=0.5, mode='gaussian')


@torch.no_grad()
def predict_with_flip_tta(model, image, inferer, device):
    """Softmax probabilities averaged over the 4 mirror combinations; returns (B, C, H, W) on the CPU."""
    image = image.to(device)
    prob_sum = None
    for axes in FLIP_AXES:
        flipped = torch.flip(image, dims=axes) if axes else image
        probs = torch.softmax(inferer(flipped, model), dim=1)
        probs = torch.flip(probs, dims=axes) if axes else probs
        prob_sum = probs if prob_sum is None else prob_sum + probs
    return (prob_sum / len(FLIP_AXES)).cpu()


@torch.no_grad()
def predict_probs(models, image_path, val_transforms, inferer, device):
    """Softmax probabilities (C, H, W) for one image file: mirror TTA per model, then the mean over models."""
    x = val_transforms({'image': image_path})['image'].unsqueeze(0)
    probs = [predict_with_flip_tta(m, x, inferer, device)[0] for m in models]
    return torch.stack(probs, dim=0).mean(dim=0)
