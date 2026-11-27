# utils/preprocess.py
#
# This file handles all image transformations.
# PyTorch uses "transforms" — a pipeline of operations applied to each image.

import torch
from torchvision import transforms

# Class names, labels, colours and the ImageNet statistics live in
# utils/class_info.py so the web server can use them without PyTorch.
# They are re-exported here so existing imports keep working.
from utils.class_info import (  # noqa: F401
    CLASS_NAMES,
    CLASS_TO_IDX,
    CLASS_LABELS,
    CLASS_DESCRIPTIONS,
    CLASS_COLORS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def get_train_transforms():
    """
    Transforms applied to TRAINING images only.
    We add augmentation (random flips, rotations) to make the model
    more robust — it learns to recognise DR regardless of image angle.
    """
    return transforms.Compose([
        # Step 1: Resize to slightly larger than needed, then random crop
        # This gives spatial variety — the model sees different crops each epoch
        transforms.Resize((256, 256)),
        transforms.RandomCrop(IMAGE_SIZE),

        # Step 2: Augmentations — simulate real-world variation
        transforms.RandomHorizontalFlip(p=0.5),   # 50% chance of left-right flip
        transforms.RandomVerticalFlip(p=0.5),     # retinal images look similar flipped
        transforms.RandomRotation(degrees=15),    # rotate up to 15 degrees
        transforms.ColorJitter(                   # slight colour variation
            brightness=0.2,
            contrast=0.2,
            saturation=0.1
        ),

        # Step 3: Convert PIL Image → PyTorch Tensor (values become 0.0–1.0)
        transforms.ToTensor(),

        # Step 4: Normalise using ImageNet stats
        # Formula: (pixel - mean) / std   →   values centred around 0
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms():
    """
    Transforms applied to VALIDATION and TEST images.
    No augmentation here — we want a fair, consistent evaluation.
    Just resize, centre crop, and normalise.
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(IMAGE_SIZE),   # always the centre, not random
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_inference_transforms():
    """
    Transforms for a SINGLE image uploaded through the web app.
    Same as validation — no augmentation, just clean preprocessing.
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])