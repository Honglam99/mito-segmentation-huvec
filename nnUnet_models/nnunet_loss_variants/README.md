# nnU-Net loss variants

Trainers for the two loss variants compared with the default Dice + cross-entropy loss. The final model does not
need them.

| `MODEL` in the notebook | Trainer | Loss |
|---|---|---|
| `'topk'` | `nnUNetTrainerDiceTopK10Loss_100epochs` | Dice + TopK10 cross-entropy: nnU-Net's built-in `nnUNetTrainerDiceTopK10Loss`, set to 100 epochs |
| `'cldice'` | `nnUNetTrainer_CE_DC_CLDC_ignore_100epochs` | Dice + cross-entropy + soft clDice (weights 1, 2, 1), 100 epochs; the clDice term excludes ignore-labeled pixels |

The clDice trainer and losses are adapted from https://github.com/PengchengShi1220/cbDice (Apache-2.0, license text
in `LICENSE_cbDice.txt`); the change
makes the clDice term exclude nnU-Net's ignore label (see the header of `cldice_loss_ignore.py`). `soft_skeleton.py`
is the soft skeletonization of the clDice authors (Shit et al., CVPR 2021; https://github.com/jocpae/clDice, MIT),
copied unchanged.

**Install:** nnU-Net only looks for trainers inside its own package, so `install.py` copies the five files there.
The notebook runs it automatically when `MODEL = 'cldice'` or `'topk'`; to install by hand, run `python install.py`.
