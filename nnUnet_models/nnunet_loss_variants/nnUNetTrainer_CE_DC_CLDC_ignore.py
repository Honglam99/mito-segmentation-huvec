# Adapted from PengchengShi1220/cbDice's nnUNetTrainer_CE_DC_CLDC (Apache-2.0), which
# builds on Shit et al. CVPR 2021 (soft-clDice) and Shi et al. MICCAI 2024 (cbDice).
# This variant uses DC_and_CE_and_CLDC_ignore_loss / SoftclDiceLossIgnore instead of
# the upstream classes, so the clDice term correctly excludes nnU-Net's ignore-label
# pixels (label value 2) rather than counting them as foreground -- see
# cldice_loss_ignore.py for the rationale. Needed for ignore-region datasets;

import numpy as np
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.compound_cldice_loss_ignore import DC_and_CE_and_CLDC_ignore_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_CE_DC_CLDC_ignore(nnUNetTrainer):

    def _build_loss(self):

        deep_supervision_scales = self._get_deep_supervision_scales()

        weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        weights[-1] = 0
        weights = weights / weights.sum()

        lambda_cldice = 1.0
        lambda_dice = 1.0
        lambda_ce = lambda_dice + lambda_cldice

        loss = DC_and_CE_and_CLDC_ignore_loss({'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {},
                                    {'iter_': 10, 'smooth': 1e-3},
                                    weight_ce=lambda_ce, weight_dice=lambda_dice, weight_cldice=lambda_cldice, ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)

        self.print_to_log_file("lambda_cldice: %s" % str(lambda_cldice))
        self.print_to_log_file("lambda_dice: %s" % str(lambda_dice))
        self.print_to_log_file("lambda_ce: %s" % str(lambda_ce))

        loss = DeepSupervisionWrapper(loss, weights)
        return loss


class nnUNetTrainer_CE_DC_CLDC_ignore_100epochs(nnUNetTrainer_CE_DC_CLDC_ignore):
    """Same loss as nnUNetTrainer_CE_DC_CLDC_ignore, capped at 100 epochs to match
    this project's nnUNetTrainer_100epochs baseline for a fair, matched-budget comparison."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device=None):
        import torch
        device = device if device is not None else torch.device('cuda')
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
