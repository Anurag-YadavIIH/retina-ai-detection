# utils/fundus.py
#
# How a fundus photo is turned into classifier input. Used by the web app
# (predict.py) and by export_onnx.py, and identical to the training notebook
# (notebook/kaggle_train_classifier_aptos.ipynb), so the model sees the same
# kind of input in training and in use. No PyTorch import, so the web server
# stays small.
#
# Two layouts, chosen by the model's input size (read from the ONNX file):
#   512 (v3.1, current): crop away the black border around the eye, then a
#                        bilinear resize of the whole eye to 512x512.
#   224 (v1, v2):        resize to 256x256, then take the centre 224x224,
#                        as in utils/preprocess.get_inference_transforms().

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fundus_box(rgb, threshold=7, min_fraction=0.02):
    """
    (top, bottom, left, right) of the eye, bottom and right exclusive: the
    rows and columns in which at least `min_fraction` of pixels are brighter
    than `threshold`. The fraction ignores stray noisy pixels in the dark
    border. The whole image if no eye is found (for example, all dark).
    """
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    mask = gray > threshold
    rows = np.where(mask.mean(axis=1) > min_fraction)[0]
    cols = np.where(mask.mean(axis=0) > min_fraction)[0]
    if len(rows) < 2 or len(cols) < 2:
        return 0, rgb.shape[0], 0, rgb.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def crop_to_fundus(rgb, threshold=7, min_fraction=0.02):
    """Cut away the dark border around the eye (see fundus_box)."""
    top, bottom, left, right = fundus_box(rgb, threshold, min_fraction)
    return rgb[top:bottom, left:right]


def eye_display(image, max_side=512):
    """The photo cropped to the eye, long side at most `max_side`, as JPEG-ready RGB."""
    eye = Image.fromarray(crop_to_fundus(np.asarray(image.convert("RGB"))))
    eye.thumbnail((max_side, max_side), Image.BILINEAR)
    return eye


def classifier_view(image, size):
    """The RGB uint8 image the classifier sees, `size` x `size` pixels."""
    if size == 224:
        resized = image.resize((256, 256), Image.BILINEAR)
        offset = int(round((256 - 224) / 2.0))
        return np.asarray(resized.crop((offset, offset, offset + 224, offset + 224)))
    eye = crop_to_fundus(np.asarray(image.convert("RGB")))
    return np.asarray(Image.fromarray(eye).resize((size, size), Image.BILINEAR))


def eye_shape(image):
    """(height, width) of the eye after cropping, for showing the heatmap in the eye's real proportions."""
    return crop_to_fundus(np.asarray(image.convert("RGB"))).shape[:2]


def to_model_input(view):
    """uint8 HxWx3 -> float32 [1, 3, H, W], ImageNet-normalised."""
    pixels = (view.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
