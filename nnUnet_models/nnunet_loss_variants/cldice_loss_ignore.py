# Modified cldice_loss.py (originally ported from PengchengShi1220/cbDice,
# Apache-2.0, building on Shit et al. CVPR 2021 soft-clDice) -- adapted to 
# handle nnU-Net's ignore label.
#
# The upstream SoftclDiceLoss defines foreground as `y_true > 0`, which is correct
# only when labels are {0: background, 1: foreground}. With an ignore label present
# (nnU-Net's {0: background, 1: foreground, 2: ignore}, that definition would count 
# every ignore-region pixel as real foreground and corrupt the skeleton computed 
# from ground truth. This version instead:
#   - defines foreground as `y_true == 1` (never counts the ignore label as foreground)
#   - additionally zeroes out ignore-region pixels in both the predicted-probability
#     map and the ground-truth map (via an optional `loss_mask`) 
#     before skeletonizing, so ignore pixels contribute
#     nothing to either the "predicted skeleton" or "true skeleton" terms.

import torch
from nnunetv2.training.loss.soft_skeleton import SoftSkeletonize


class SoftclDiceLossIgnore(torch.nn.Module):
    def __init__(self, iter_=10, smooth=1.):
        super(SoftclDiceLossIgnore, self).__init__()
        self.smooth = smooth

        # Morphological skeletonization: https://github.com/jocpae/clDice/tree/master/cldice_loss/pytorch
        self.m_skeletonize = SoftSkeletonize(num_iter=iter_)

    def forward(self, y_pred, y_true, loss_mask=None):
        """
        Args:
            y_pred (torch.Tensor): Network output with shape (b, c, x, y(, z)).
            y_true (torch.Tensor): Ground truth labels with shape (b, 1, x, y(, z)).
            loss_mask (torch.Tensor, optional): 1 for valid (non-ignore) pixels, 0 for
                ignore-region pixels, shape (b, 1, x, y(, z)). Matches the convention
                used by nnU-Net's own Dice loss `loss_mask` argument.
        """
        y_pred_fore = y_pred[:, 1:]
        y_pred_fore = torch.max(y_pred_fore, dim=1, keepdim=True)[0]  # C foreground channels -> 1 channel
        y_pred_binary = torch.cat([y_pred[:, :1], y_pred_fore], dim=1)
        y_prob_binary = torch.softmax(y_pred_binary, 1)
        y_pred_prob = y_prob_binary[:, 1]

        with torch.no_grad():
            # only the real foreground label counts -- never the ignore label
            y_true_fg = (y_true == 1).squeeze(1).float()
            y_pred_hard = (y_pred_prob > 0.5).float()

            if loss_mask is not None:
                m = loss_mask.squeeze(1).float()
                y_true_fg = y_true_fg * m
                y_pred_hard = y_pred_hard * m

            skel_pred_hard = self.m_skeletonize(y_pred_hard.unsqueeze(1)).squeeze(1)
            skel_true = self.m_skeletonize(y_true_fg.unsqueeze(1)).squeeze(1)

        y_pred_prob_masked = y_pred_prob * m if loss_mask is not None else y_pred_prob
        skel_pred_prob = skel_pred_hard * y_pred_prob_masked

        tprec = (torch.sum(torch.multiply(skel_pred_prob, y_true_fg)) + self.smooth) / (torch.sum(skel_pred_prob) + self.smooth)
        tsens = (torch.sum(torch.multiply(skel_true, y_pred_prob_masked)) + self.smooth) / (torch.sum(skel_true) + self.smooth)
        cl_dice_loss = - 2.0 * (tprec * tsens) / (tprec + tsens)

        return cl_dice_loss
