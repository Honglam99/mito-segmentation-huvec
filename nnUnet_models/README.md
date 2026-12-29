# nnU-Net models

The nnU-Net model of the paper and its architecture and loss variants, trained and scored with one notebook,
`nnUNet_mito_HUVEC.ipynb`. Every model step (planning, preprocessing, training, prediction) uses nnU-Net's own
commands (nnunetv2 2.7.0).

| `MODEL` | Network | Loss | Plans | Trainer |
|---|---|---|---|---|
| `'nnunet'` (default) | nnU-Net's 2D U-Net | Dice + cross-entropy | `nnUNetPlans` | `nnUNetTrainer_100epochs` |
| `'resenc'` | residual-encoder U-Net, ResEnc M preset (Isensee et al., 2024) | Dice + cross-entropy | `nnUNetResEncUNetMPlans` | `nnUNetTrainer_100epochs` |
| `'cldice'` | nnU-Net's 2D U-Net | Dice + cross-entropy + soft clDice | `nnUNetPlans` | `nnUNetTrainer_CE_DC_CLDC_ignore_100epochs` |
| `'topk'` | nnU-Net's 2D U-Net | Dice + TopK10 cross-entropy | `nnUNetPlans` | `nnUNetTrainerDiceTopK10Loss_100epochs` |

`LABELS` selects the training labels: `'ri_aligned_mask'` (default) or `'fluo_mask'` (the fluorescence-derived
masks). Each model is scored against the labels it was trained on. The defaults train the same configuration as the
released model.

## Run

1. Create the environment in `../environment.yml` (shared by both notebooks) and select its kernel.
2. Open `nnUNet_mito_HUVEC.ipynb` from this folder; for `'cldice'` and `'topk'` it runs
   `nnunet_loss_variants/install.py` by its relative path.
3. Set `DATA_ROOT` (the unpacked HUVEC_MitoRI dataset, https://doi.org/10.5281/zenodo.25721892) and `NNUNET_BASE`
   (nnU-Net's working folder; `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` are created in it) in
   section 1, and `MODEL` and `LABELS` in section 2.
4. Run all cells. A CUDA GPU is needed for training.

Trained weights of the default model: https://huggingface.co/Honglam9/mito-nnunet-huvec

## Files

| File | Contents |
|---|---|
| `nnUNet_mito_HUVEC.ipynb` | dataset build, planning and preprocessing, leave-one-slide-out splits, training, test-slide prediction, metrics, figures and prediction of new images |
| `nnunet_loss_variants/` | the trainers for `'cldice'` and `'topk'` and the script that installs them into nnU-Net (see its README) |

## Training and prediction

- nnU-Net's `2d` configuration as planned for this dataset: 512 × 512 patches, batch size 10 (12 for ResEnc M),
  per-image z-score normalization, 8 resolution stages
- nnU-Net's default training: SGD with Nesterov momentum 0.99, initial learning rate 0.01 with poly decay, weight
  decay 3 × 10⁻⁵, 250 iterations per epoch, deep supervision and nnU-Net's default augmentation
- the one change from the defaults: 100 epochs instead of 1000 (`nnUNetTrainer_100epochs`, built into nnU-Net; the
  two loss-variant trainers also train for 100 epochs)
- labels: 0 background, 1 mitochondria, 2 ignore (`ignore_mask`, Shear-1 only); ignore-labeled pixels are excluded
  from the loss and the metrics
- splits: leave-one-slide-out, from the dataset's `splits.json`, written as nnU-Net's `splits_final.json`

At the end of training, nnU-Net predicts each fold's held-out slide (`fold_<k>/validation`). The test slide and new
images are predicted by `nnUNetv2_predict` with the final checkpoints of the three folds: sliding window (step 0.5,
Gaussian weighting), mirroring test-time augmentation and softmax averaged over the folds, with no postprocessing.

## Outputs

```
NNUNET_BASE/
  nnUNet_raw/Dataset500_HUVEC_MitoRI/            imagesTr, labelsTr, imagesTs, dataset.json
  nnUNet_preprocessed/Dataset500_HUVEC_MitoRI/   plans, dataset fingerprint, preprocessed images, splits_final.json
  nnUNet_results/Dataset500_HUVEC_MitoRI/<TRAINER>__<PLANS>__2d/
    fold_<k>/            training_log_<date>.txt, progress.png, checkpoint_final.pth, checkpoint_best.pth,
                         validation/<case_id>.png and summary.json (held-out slide)
    predictions_test/    <case_id>.png (non-shear test slide)
    metrics/             per_frame.csv, per_cell_frame.csv, per_cell_mean.csv,
                         summary_per_frame.csv, summary_per_cell.csv
```

With `LABELS = 'fluo_mask'` the dataset is `Dataset501_HUVEC_MitoRI_fluo`. Predictions are saved as 0 background,
1 mitochondria; `predict_folder` writes 0/255 masks.

## Run time

On an NVIDIA RTX 4090 Laptop GPU (16 GB): median time per epoch in the training logs (training and nnU-Net's
per-epoch validation) and the total for three folds of 100 epochs.

| `MODEL` | Time per epoch | 3 folds × 100 epochs |
|---|---|---|
| `'nnunet'` | 69 s | 5.7 h |
| `'resenc'` | 148 s | 12.3 h |
| `'cldice'` | 82 s | 6.8 h |
| `'topk'` | 70 s | 5.8 h |

## Credits

- nnU-Net (Isensee et al., 2021; Apache-2.0): planning, preprocessing, training and prediction, the ResEnc M preset
  (Isensee et al., 2024) and the TopK10 trainer.
- cbDice (Shi et al., 2024; Apache-2.0, license text in `nnunet_loss_variants/LICENSE_cbDice.txt`): the clDice
  trainer and losses, adapted to exclude the ignore label.
- clDice (Shit et al., 2021; MIT): the soft skeletonization, copied unchanged.

References

- Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep
  learning-based biomedical image segmentation. Nat Methods 18, 203–211 (2021).
- Isensee F, Wald T, Ulrich C, Baumgartner M, Roy S, Maier-Hein KH, Jaeger PF. nnU-Net revisited: A call for
  rigorous validation in 3D medical image segmentation. MICCAI 2024.
- Shi P, Hu J, Yang Y, Gao Z, Liu W, Ma T. Centerline boundary dice loss for vascular segmentation. MICCAI 2024,
  46–56.
  https://github.com/PengchengShi1220/cbDice
- Shit S, Paetzold JC, Sekuboyina A, Ezhov I, Unger A, Zhylka A, Pluim JPW, Bauer U, Menze BH. clDice – a novel
  topology-preserving loss function for tubular structure segmentation. CVPR 2021. https://github.com/jocpae/clDice
