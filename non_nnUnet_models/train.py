"""Training of one cross-validation fold, with nnU-Net's training budget (100 epochs of 250 iterations, batch and
patch size from nnU-Net's plans) and poly learning-rate decay, but AdamW instead of SGD and no deep supervision.
The final checkpoint is used, as in nnU-Net; the per-epoch validation Dice is only logged."""

import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from monai.data import CacheDataset, DataLoader
from PIL import Image
from torch.utils.data import RandomSampler

from inference import build_inferer, predict_probs
from loss import IgnoreAwareDiceCELoss, masked_dice_score
from models import NORMALIZATION, build_model
from transforms import get_train_transforms, get_val_transforms

IGNORE_LABEL = 2


def set_poly_lr(optimizer, epoch, max_epochs, initial_lr, exponent=0.9):
    """nnU-Net's poly schedule, updated once per epoch."""
    lr = initial_lr * (1 - epoch / max_epochs) ** exponent
    for g in optimizer.param_groups:
        g['lr'] = lr
    return lr


def save_label_png(mask, path):
    Image.fromarray(mask.astype(np.uint8)).save(path)


def file_dicts(case_ids, images_dir, labels_dir):
    return [{'image': os.path.join(images_dir, f'{c}_0000.png'),
             'label': os.path.join(labels_dir, f'{c}.png')} for c in case_ids]


def load_fold_model(model_name, out_dir, fold, device):
    model = build_model(model_name, pretrained=False).to(device)
    ckpt = os.path.join(out_dir, f'fold_{fold}', 'checkpoint_final.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model.eval()


def train_one_fold(model_name, fold, train_ids, val_ids, images_dir, labels_dir, out_dir, device,
                   num_epochs=100, iterations_per_epoch=250, batch_size=10, initial_lr=3e-4, weight_decay=3e-5,
                   use_bf16=True, seed=12345):
    fold_dir = os.path.join(out_dir, f'fold_{fold}')
    val_dir = os.path.join(fold_dir, 'validation')
    if os.path.isdir(val_dir) and all(os.path.exists(os.path.join(val_dir, f'{c}.png')) for c in val_ids):
        print(f'fold {fold}: already trained, skipping (delete {fold_dir} to retrain)')
        return
    os.makedirs(val_dir, exist_ok=True)

    train_tf = get_train_transforms(NORMALIZATION[model_name])
    val_tf = get_val_transforms(NORMALIZATION[model_name])
    inferer = build_inferer()

    random.seed(seed + fold); np.random.seed(seed + fold); torch.manual_seed(seed + fold)

    train_ds = CacheDataset(file_dicts(train_ids, images_dir, labels_dir), transform=train_tf, progress=False)
    val_ds = CacheDataset(file_dicts(val_ids, images_dir, labels_dir), transform=val_tf, progress=False)
    sampler = RandomSampler(train_ds, replacement=True, num_samples=iterations_per_epoch * batch_size)
    # num_workers=0: worker processes hang inside Jupyter on Windows
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(model_name, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
    criterion = IgnoreAwareDiceCELoss(ignore_label=IGNORE_LABEL)

    history = {'epoch': [], 'train_loss': [], 'val_dice': [], 'lr': [], 'epoch_time_s': []}
    with open(os.path.join(fold_dir, 'training_log.txt'), 'w') as log:
        log.write(f'fold {fold} -- {model_name}: train={len(train_ids)} val={len(val_ids)}, '
                  f'{num_epochs} epochs x {iterations_per_epoch} it, batch {batch_size}, lr {initial_lr}\n')
        for epoch in range(num_epochs):
            t0 = time.time()
            lr = set_poly_lr(optimizer, epoch, num_epochs, initial_lr)

            model.train()
            running, n_seen = 0.0, 0
            for batch in train_loader:
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16 and device.type == 'cuda'):
                    logits = model(images)
                loss = criterion(logits.float(), labels)
                loss.backward()
                optimizer.step()
                running += loss.item() * images.shape[0]; n_seen += images.shape[0]

            model.eval()
            with torch.no_grad():
                val_dice = float(np.mean([
                    masked_dice_score(model(b['image'].to(device)), b['label'].to(device), IGNORE_LABEL)
                    for b in val_loader]))

            torch.save(model.state_dict(), os.path.join(fold_dir, 'checkpoint_final.pt'))
            dt = time.time() - t0
            for k, v in zip(history, [epoch, running / n_seen, val_dice, lr, dt]):
                history[k].append(v)
            line = (f'epoch {epoch:03d}  lr={lr:.2e}  train_loss={running / n_seen:.4f}  '
                    f'val_dice(log only)={val_dice:.4f}  {dt:.0f}s')
            print(line); log.write(line + '\n'); log.flush()

    with open(os.path.join(fold_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history['epoch'], history['train_loss']); axes[0].set_title(f'fold {fold} -- train loss')
    axes[1].plot(history['epoch'], history['val_dice']); axes[1].set_title(f'fold {fold} -- val Dice (log only)')
    for ax in axes:
        ax.set_xlabel('epoch')
    fig.tight_layout(); fig.savefig(os.path.join(fold_dir, 'progress.png')); plt.close(fig)

    # held-out predictions with the final weights, mirror TTA
    model.eval()
    for c in val_ids:
        probs = predict_probs([model], os.path.join(images_dir, f'{c}_0000.png'), val_tf, inferer, device)
        save_label_png(probs.numpy().argmax(axis=0), os.path.join(val_dir, f'{c}.png'))
    print(f'fold {fold}: {len(val_ids)} held-out predictions -> {val_dir}')
    del model, optimizer
    torch.cuda.empty_cache()
