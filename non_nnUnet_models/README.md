# Comparison models

The four networks compared with nnU-Net in the paper (Table S4), trained and scored with one notebook,
`comparison_models_HUVEC.ipynb`. They use the same images, RI-aligned masks, leave-one-slide-out folds, Dice +
cross-entropy loss, training budget and metric code as the nnU-Net model in `../nnUnet_models/`.

| `MODEL` | Network | Parameters | Input |
|---|---|---|---|
| `'unet'` | standard U-Net (Ronneberger et al., 2015), trained from scratch | 31.0M | per-image z-score, 1 channel |
| `'resnet18_unet'` | U-Net decoder on an ImageNet-pretrained ResNet-18 encoder (He et al., 2016) | 14.3M | ImageNet normalization, 3 channels |
| `'deeplabv3'` | DeepLabV3 head (Chen et al., 2017) on the same pretrained ResNet-18, output stride 8 | 15.9M | ImageNet normalization, 3 channels |
| `'segformer'` | SegFormer-B1 (Xie et al., 2021), ImageNet-pretrained MiT-B1 encoder | 13.7M | ImageNet normalization, 3 channels |

## Run

1. Create the environment in `../environment.yml` (shared by both notebooks) and select its kernel.
2. Open `comparison_models_HUVEC.ipynb` from this folder; it imports the modules listed below.
3. Set `DATA_ROOT` (the unpacked HUVEC_MitoRI dataset, https://doi.org/10.5281/zenodo.25721892) and `WORK_DIR`
   (a working folder) in section 1, and `MODEL` in section 2.
4. Run all cells. A CUDA GPU is needed for training.

The ImageNet encoder weights are downloaded on first use: ResNet-18 by torchvision, MiT-B1 by Segmentation Models
PyTorch from the Hugging Face Hub (`smp-hub/mit_b1.imagenet`). Folds that are already complete are skipped when the
notebook is run again; a fold interrupted during training starts again from epoch 0.

## Files

| File | Contents |
|---|---|
| `comparison_models_HUVEC.ipynb` | training data, folds, training, test-slide prediction, metrics, figures and prediction of new images |
| `models.py` | the four networks; `build_model(name)` |
| `transforms.py` | image loading, normalization and augmentation with MONAI: nnU-Net's default 2D augmentation, rebuilt from MONAI transforms (the differences are listed in the file header) |
| `loss.py` | Dice + cross-entropy that excludes ignore-labeled pixels, as nnU-Net's loss for this dataset |
| `train.py` | training of one fold, prediction of its held-out slide and loading of trained folds |
| `inference.py` | sliding-window prediction with mirror test-time augmentation and softmax averaging over folds |

## Training and prediction

The settings are the same for all four models (`TRAINING` in the notebook):

- AdamW, learning rate 3 × 10⁻⁴ with poly decay (exponent 0.9), weight decay 3 × 10⁻⁵
- 100 epochs of 250 iterations, batch size 10, 512 × 512 patches: nnU-Net's training budget and the batch and patch
  size its planner selected for this dataset
- bf16 mixed precision, no deep supervision, random seed 12345 + fold
- the final checkpoint of each fold is used; the per-epoch Dice on the held-out slide is only logged

Prediction follows nnU-Net: sliding window (512 × 512, Gaussian weighting), mirroring over the four flip
combinations, softmax averaged over the three fold models for the test slide and new images, argmax and no
postprocessing.

## Outputs

```
WORK_DIR/
  data/                    imagesTr, labelsTr, imagesTs
  results/<MODEL>/
    fold_<k>/              training_log.txt, history.json, progress.png, checkpoint_final.pt,
                           validation/<case_id>.png (held-out slide)
    predictions_test/      <case_id>.png (non-shear test slide)
    metrics/               per_frame.csv, per_cell_frame.csv, per_cell_mean.csv,
                           summary_per_frame.csv, summary_per_cell.csv
```

Predictions are saved as 0 background, 1 mitochondria; `predict_folder` writes 0/255 masks.

## Run time

On an NVIDIA RTX 4090 Laptop GPU (16 GB) with no other job running, measured with this notebook: time per epoch
(training and the logged held-out Dice), the total for three folds of 100 epochs and peak GPU memory.

| `MODEL` | Time per epoch | 3 folds × 100 epochs | Peak GPU memory |
|---|---|---|---|
| `'unet'` | 165 s | 13.8 h | 8.4 GB |
| `'resnet18_unet'` | 52 s | 4.3 h | 2.2 GB |
| `'deeplabv3'` | 60 s | 5.0 h | 1.9 GB |
| `'segformer'` | 59 s | 4.9 h | 5.0 GB |

## Credits

- MONAI (Apache-2.0): image loading, augmentation transforms and sliding-window inference.
- torchvision (BSD-3-Clause): ResNet-18 with its ImageNet weights and the DeepLabV3 head.
- Segmentation Models PyTorch (MIT): SegFormer-B1 and its MiT-B1 ImageNet weights (license on the Hugging Face
  model card: "other").
- The loss, training budget, augmentation and prediction follow nnU-Net (Isensee et al., 2021).

References

- Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015.
- He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR 2016.
- Chen L-C, Papandreou G, Schroff F, Adam H. Rethinking atrous convolution for semantic image segmentation.
  arXiv:1706.05587, 2017.
- Xie E, Wang W, Yu Z, Anandkumar A, Alvarez JM, Luo P. SegFormer: Simple and efficient design for semantic
  segmentation with transformers. NeurIPS 2021.
- Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep
  learning-based biomedical image segmentation. Nat Methods 18, 203–211 (2021).
- Cardoso MJ et al. MONAI: An open-source framework for deep learning in healthcare. arXiv:2211.02701, 2022.
- Iakubovskii P. Segmentation Models PyTorch. https://github.com/qubvel-org/segmentation_models.pytorch
