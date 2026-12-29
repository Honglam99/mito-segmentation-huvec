# Label-Free Segmentation of Endothelial Mitochondria in Live-Cell Holotomography via Fluorescence-Guided Annotation and nnU-Net

Code for the paper by Thi Anh Hong Lam, Juliette Noyer, Armin Moghadam and Patrick Jurney. A 2D nnU-Net segments
mitochondria in refractive-index (RI) maximum-intensity projections of live human umbilical vein endothelial cells
(HUVECs). It is trained on RI-aligned masks built by fluorescence-guided annotation and then needs only the RI image.

| Folder or file | Contents |
|---|---|
| `nnUnet_models/` | the nnU-Net model of the paper and its architecture and loss variants (ResEnc M, clDice, TopK10), trained with nnU-Net's own commands |
| `non_nnUnet_models/` | the four comparison models (standard U-Net, ResNet18-UNet, DeepLabV3, SegFormer-B1), with the same data, folds and metric code |
| `environment.yml` | the conda environment for both notebooks |

Each folder has one notebook and a README with its settings, outputs and run time.

## Getting started

```
conda env create -f environment.yml
conda activate mito-nnunet-huvec
python -m ipykernel install --user --name mito-nnunet-huvec --display-name "Python (mito-nnunet-huvec)"
```

Then download and unpack the dataset, open the notebook in `nnUnet_models/` or `non_nnUnet_models/` from its own
folder, select the "Python (mito-nnunet-huvec)" kernel and set the paths in section 1. Tested on Windows 11 with an
NVIDIA RTX 4090 Laptop GPU (CUDA 12.1); a CUDA GPU is needed for training.

## Data, weights and web app

- Dataset (HUVEC_MitoRI, CC BY 4.0): https://doi.org/10.5281/zenodo.25721892
- Trained weights of the nnU-Net model (3-fold ensemble, Apache-2.0): https://huggingface.co/Honglam9/mito-nnunet-huvec
- Web app that runs the trained model on RI images: https://mito-segmentation-app.streamlit.app/

## Citation

GitHub's **Cite this repository** button gives the citation for this code (from `CITATION.cff`). Please also cite
the paper.

## License

The code is released under the Apache License 2.0 (`LICENSE`). Files adapted from other projects keep their
licenses, as noted in their headers: the clDice trainer and losses in `nnUnet_models/nnunet_loss_variants/` are
adapted from cbDice (Apache-2.0, `LICENSE_cbDice.txt`), and `soft_skeleton.py` is from clDice (MIT).
