# Thin wrapper around the stock nnUNetTrainerDiceTopK10Loss (already shipped in
# nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerTopkLoss) that only caps
# num_epochs at 100, matching this project's other *_100epochs baselines. No loss
# logic added or changed here -- DC_and_topk_loss (Dice on all pixels + CE on only
# the hardest k=10% of pixels) is used exactly as nnU-Net ships it, including its
# existing, correct handling of the ignore label (CrossEntropyLoss's ignore_index
# forces ignore-region pixels to exactly 0 loss, so top-k practically never selects
# them -- verified directly against this installed nnunetv2 before use).
import torch
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerTopkLoss import nnUNetTrainerDiceTopK10Loss


class nnUNetTrainerDiceTopK10Loss_100epochs(nnUNetTrainerDiceTopK10Loss):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
