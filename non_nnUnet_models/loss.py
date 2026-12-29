"""Dice + cross-entropy loss with an ignore label, as nnU-Net's DC_and_CE_loss for this dataset
(weight_ce = weight_dice = 1, foreground Dice only, batch Dice, smooth 1e-5). Ignore pixels (label 2) count in
neither the Dice sums nor the cross-entropy mean."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class IgnoreAwareDiceCELoss(nn.Module):

    def __init__(self, ignore_label, include_background=False, batch=True, smooth_nr=1e-5, smooth_dr=1e-5,
                 lambda_dice=1.0, lambda_ce=1.0):
        super().__init__()
        self.ignore_label = ignore_label
        self.include_background = include_background
        self.batch = batch
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr
        self.lambda_dice = lambda_dice
        self.lambda_ce = lambda_ce

    def forward(self, pred, target):
        # pred: (B, C, H, W) logits; target: (B, 1, H, W) integer labels, may contain ignore_label
        target = target.long()
        valid = target != self.ignore_label
        safe_target = target.clone()
        safe_target[~valid] = 0                      # keep one_hot and cross-entropy within the class range

        num_classes = pred.shape[1]
        valid_f = valid.float()

        ce_per_pixel = F.cross_entropy(pred, safe_target[:, 0], reduction='none')
        ce_loss = (ce_per_pixel * valid_f[:, 0]).sum() / valid_f.sum().clamp_min(1.0)

        probs = torch.softmax(pred, dim=1) * valid_f
        target_onehot = F.one_hot(safe_target[:, 0], num_classes).permute(0, 3, 1, 2).float() * valid_f
        if not self.include_background:
            probs = probs[:, 1:]
            target_onehot = target_onehot[:, 1:]

        reduce_dims = [0, 2, 3] if self.batch else [2, 3]
        intersection = (probs * target_onehot).sum(dim=reduce_dims)
        denom = probs.sum(dim=reduce_dims) + target_onehot.sum(dim=reduce_dims)
        dice_loss = 1 - ((2 * intersection + self.smooth_nr) / (denom + self.smooth_dr)).mean()

        return self.lambda_dice * dice_loss + self.lambda_ce * ce_loss


def masked_dice_score(logits, labels, ignore_label):
    """Foreground Dice of one validation image, ignore pixels excluded. Logged per epoch only; not used for
    model selection (the final checkpoint is used, as in nnU-Net)."""
    pred_fg = torch.softmax(logits, dim=1).argmax(dim=1, keepdim=True) == 1
    target_fg = labels == 1
    valid = labels != ignore_label
    pred_fg = pred_fg & valid
    target_fg = target_fg & valid
    intersection = (pred_fg & target_fg).sum().float()
    denom = pred_fg.sum().float() + target_fg.sum().float()
    smooth = 1e-5
    return ((2 * intersection + smooth) / (denom + smooth)).item()
