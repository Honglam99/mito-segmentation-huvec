"""Copies the loss-variant trainers and losses into the installed nnU-Net package
(nnU-Net looks for trainers only inside its own package). Run once: python install.py"""
import os
import shutil
import nnunetv2

root = os.path.dirname(nnunetv2.__file__)
here = os.path.dirname(os.path.abspath(__file__))
targets = {
    os.path.join(root, 'training', 'nnUNetTrainer', 'variants', 'loss'):
        ['nnUNetTrainerDiceTopK10Loss_100epochs.py', 'nnUNetTrainer_CE_DC_CLDC_ignore.py'],
    os.path.join(root, 'training', 'loss'):
        ['cldice_loss_ignore.py', 'compound_cldice_loss_ignore.py', 'soft_skeleton.py'],
}
for folder, files in targets.items():
    for f in files:
        shutil.copy(os.path.join(here, f), folder)
        print('copied', f, '->', folder)
