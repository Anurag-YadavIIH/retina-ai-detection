# predict.py
#
# Classifier inference for the web app, served with ONNX Runtime:
#   - load the exported classifier once (model/classifier_cam.onnx)
#   - preprocess one uploaded image exactly as in training and evaluation
#   - return the predicted grade, confidence and all class probabilities
#   - draw the heatmap over the region of the image the model actually saw
#
# Why ONNX Runtime instead of PyTorch: the free hosting tier has 512 MB of
# RAM, and importing PyTorch alone uses most of it. ONNX Runtime runs the
# same network, with the same outputs, in a fraction of the memory.
# model/classifier_cam.onnx is generated from model/retina_model_weighted.pth
# by export_onnx.py. Training and evaluation still use PyTorch.
#
# About the heatmap: ResNet18 ends in global average pooling followed by a
# single linear layer. For that architecture, Grad-CAM taken at the output
# of the last residual block reduces exactly to a weighted sum of that
# block's feature maps, using the linear layer's weights for the predicted
# class (the original CAM method). export_onnx.py builds that sum into the
# exported model, so the heatmap comes out of the same forward pass with no
# gradients needed, and it checks the result against a gradient-based
# Grad-CAM before writing the file.
#
# Used by app.py (Flask backend).

import io
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

from utils.class_info import (
    CLASS_NAMES,
    CLASS_LABELS,
    CLASS_DESCRIPTIONS,
    CLASS_COLORS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "model", "classifier_cam.onnx")

# Same geometry as utils/preprocess.get_inference_transforms():
# resize to 256x256, then take the centre 224x224.
RESIZE = 256
CROP   = 224

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
_STD  = np.array(IMAGENET_STD, dtype=np.float32)


# ─────────────────────────────────────────────
# MODEL LOADER  (load once, reuse for every request)
# ─────────────────────────────────────────────

_session = None


def make_session(path):
    """An ONNX Runtime session tuned for a small, single-request server."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1       # the free instance has 0.1 CPU
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False   # lower peak memory on a 512 MB box
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def load_model():
    """Load the classifier once and cache it."""
    global _session
    if _session is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"{MODEL_PATH} not found. Generate it with: python export_onnx.py"
            )
        _session = make_session(MODEL_PATH)
        print(f"Classifier loaded from {MODEL_PATH}")
    return _session


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(image):
    """
    Match get_inference_transforms() step for step: bilinear resize to
    256x256, centre crop to 224x224, scale to 0-1, ImageNet normalisation.

    Returns the model input [1, 3, 224, 224] and the cropped RGB image, so
    the heatmap can be drawn over exactly the pixels the model saw.
    """
    resized = image.resize((RESIZE, RESIZE), Image.BILINEAR)
    offset  = int(round((RESIZE - CROP) / 2.0))
    cropped = resized.crop((offset, offset, offset + CROP, offset + CROP))

    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    pixels = (pixels - _MEAN) / _STD
    model_input = pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    return model_input, np.asarray(cropped)


def softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


# ─────────────────────────────────────────────
# HEATMAP OVERLAY
# ─────────────────────────────────────────────

def render_heatmap(cropped_rgb, cam):
    """
    Blend the 7x7 class activation map over the 224x224 crop the model saw
    and return it as JPEG bytes (nothing is written to disk, so the app also
    runs on serverless hosts with a read-only filesystem).

    The map only covers that centre crop, so it is drawn on the crop, not
    stretched over the whole photo (which would shift every hotspot away
    from where the model actually looked).
    """
    cam = cam.astype(np.float32)
    if cam.max() > 0:
        cam = cam / cam.max()
    # Bilinear upscale of the 7x7 map to the crop size.
    cam = np.asarray(Image.fromarray(cam, mode="F").resize((CROP, CROP), Image.BILINEAR))

    levels  = np.uint8(np.clip(cam, 0, 1) * 255) / 255.0
    heatmap = jet_colormap(levels)
    overlay = np.clip(np.round(0.6 * cropped_rgb + 0.4 * heatmap), 0, 255).astype(np.uint8)

    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def jet_colormap(values):
    """
    The classic "jet" colour scale (blue, cyan, yellow, red) for values in
    0-1, as uint8 RGB. Matches OpenCV's COLORMAP_JET to within 1 of 255 per
    channel, without the 136 MB OpenCV dependency on the server.
    """
    red   = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue  = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.round(np.stack([red, green, blue], axis=-1) * 255)


# ─────────────────────────────────────────────
# MAIN PREDICTION FUNCTION  (called by app.py for every upload)
# ─────────────────────────────────────────────

def predict(image_path):
    """
    Full inference pipeline for one uploaded image.

    Returns a dict with:
        predicted_class  raw class name, e.g. "Moderate"
        label            display name, e.g. "Moderate DR"
        confidence       winning class probability, in percent
        all_scores       class name -> probability in percent, all 5 classes
        description      one-sentence clinical description
        color            hex colour for the UI badge
        heatmap_jpeg     the heatmap overlay as JPEG bytes
    """
    session = load_model()

    image = Image.open(image_path).convert("RGB")
    model_input, cropped_rgb = preprocess(image)

    logits, cams = session.run(None, {"image": model_input})
    probabilities = softmax(logits[0])
    pred_idx      = int(probabilities.argmax())
    predicted     = CLASS_NAMES[pred_idx]

    return {
        "predicted_class": predicted,
        "label":           CLASS_LABELS[predicted],
        "confidence":      round(float(probabilities[pred_idx]) * 100, 1),
        "all_scores":      {
            CLASS_NAMES[i]: round(float(p) * 100, 1)
            for i, p in enumerate(probabilities)
        },
        "description":     CLASS_DESCRIPTIONS[predicted],
        "color":           CLASS_COLORS[predicted],
        "heatmap_jpeg":    render_heatmap(cropped_rgb, cams[0, pred_idx]),
    }
