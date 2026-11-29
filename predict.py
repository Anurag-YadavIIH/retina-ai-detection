# predict.py
#
# Classifier inference for the web app, served with ONNX Runtime:
#   - load the exported classifier once (model/classifier_cam.onnx)
#   - prepare one uploaded photo exactly as in training (utils/fundus.py)
#   - return the predicted grade, confidence and all class probabilities
#   - draw the heatmap over the image the model actually saw
#
# Why ONNX Runtime instead of PyTorch: importing PyTorch alone uses most of
# a small server's memory. ONNX Runtime runs the same network, with the same
# outputs, in a fraction of it. Training and export still use PyTorch.
#
# The current model is v3.1 (ResNet50, 512x512, trained on original APTOS
# photos cropped to the eye). The input size is read from the ONNX file, so
# the older 224x224 models (v1, v2) still work with this code.
#
# About the heatmap: ResNet ends in global average pooling followed by a
# single linear layer. For that architecture, Grad-CAM taken at the output
# of the last residual block reduces exactly to a weighted sum of that
# block's feature maps, using the linear layer's weights for the predicted
# class (the original CAM method). export_onnx.py builds that sum into the
# exported model, so the heatmap comes out of the same forward pass with no
# gradients needed, and checks it against a gradient-based Grad-CAM.
#
# Used by app.py (Flask backend).

import io
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

from utils.class_info import CLASS_NAMES, CLASS_LABELS, CLASS_DESCRIPTIONS, CLASS_COLORS
from utils.fundus import classifier_view, eye_display, eye_shape, to_model_input
from utils.quality import warnings_for
from utils import timing
from utils.runtime import ort_threads

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "model", "classifier_cam.onnx")
# The referral threshold and its validated performance belong to one model,
# so they live next to it. Without this file no referral advice is shown.
CARD_PATH    = os.path.join(PROJECT_ROOT, "model", "classifier_card.json")

# ONNX Runtime threads: one per CPU the server has, at most 4 (2 on Vercel,
# 1 on Render's free 0.1 CPU). See utils/runtime.py; ORT_THREADS overrides.
ORT_THREADS = ort_threads()

_session = None
_input_size = None
_card = None


def make_session(path):
    """An ONNX Runtime session tuned for a small, single-request server."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ORT_THREADS
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False   # lower peak memory
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def load_model():
    """Load the classifier once and cache it, with its square input size."""
    global _session, _input_size, _card
    if _session is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(f"{MODEL_PATH} not found. Generate it with: python export_onnx.py")
        _session = make_session(MODEL_PATH)
        height = _session.get_inputs()[0].shape[2]
        _input_size = height if isinstance(height, int) and height > 0 else 224
        print(f"Classifier loaded from {MODEL_PATH} ({_input_size}x{_input_size} input)")
        if os.path.isfile(CARD_PATH):
            with open(CARD_PATH) as f:
                _card = json.load(f)
    return _session


def softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def jet_colormap(values):
    """
    The classic "jet" colour scale (blue, cyan, yellow, red) for values in
    0-1, as RGB in 0-255. Matches OpenCV's COLORMAP_JET to within 1 of 255
    per channel, without the OpenCV dependency on the server.
    """
    red   = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue  = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.round(np.stack([red, green, blue], axis=-1) * 255)


def display_weight(view_rgb):
    """
    Where the heatmap may show colour: inside the eye, fading out over the
    last few pixels of the eye and of the picture. Without this the map often
    lights up the dark border or the edge where the camera cut the eye off,
    which says nothing about the retina (networks often respond to the edge
    of the picture itself). Display only: the grade is unchanged. Hotspots
    inside the eye, including along its round rim, are left visible.
    """
    height, width = view_rgb.shape[:2]
    inside = Image.fromarray(((view_rgb.mean(axis=2) > 12) * 255).astype(np.uint8))
    inside = inside.filter(ImageFilter.MinFilter(13)).filter(ImageFilter.GaussianBlur(4))
    band = max(8, round(0.07 * max(width, height)))
    ys, xs = np.arange(height)[:, None], np.arange(width)[None, :]
    edge = np.minimum(np.minimum(ys, height - 1 - ys), np.minimum(xs, width - 1 - xs))
    return np.asarray(inside, dtype=np.float32) / 255.0 * np.clip(edge / band, 0, 1)


def referral(probabilities):
    """Refer or not, from the summed probability of the referable grades."""
    if _card is None:
        return None
    p_ref = float(sum(probabilities[CLASS_NAMES.index(c)] for c in _card["referable_classes"]))
    return {"refer": p_ref >= _card["referable_threshold"],
            "probability": round(p_ref * 100, 1),
            "threshold": round(_card["referable_threshold"] * 100, 1),
            "test_sensitivity": round(_card["test_sensitivity"] * 100, 1),
            "test_specificity": round(_card["test_specificity"] * 100, 1),
            "test_patients": _card["test_patients"]}


def render_heatmap(view_rgb, cam, display_shape=None):
    """
    Blend the class activation map over the image the model saw and return
    JPEG bytes. Nothing is written to disk (Vercel's filesystem is read-only).
    The map covers exactly that image, so it is drawn on it, not stretched
    over the original photo (which would shift every hotspot).
    """
    height, width = view_rgb.shape[:2]
    cam = np.asarray(Image.fromarray(cam.astype(np.float32), mode="F").resize((width, height), Image.BILINEAR))
    cam = cam * display_weight(view_rgb)
    if cam.max() > 0:
        cam = cam / cam.max()
    levels  = np.uint8(np.clip(cam, 0, 1) * 255) / 255.0
    overlay = Image.fromarray(np.clip(np.round(0.6 * view_rgb + 0.4 * jet_colormap(levels)), 0, 255).astype(np.uint8))
    if display_shape is not None:
        # The model sees the eye stretched to a square; show it in its real
        # proportions (same pixels, long side kept), so it matches the photo.
        eye_h, eye_w = display_shape
        scale = max(width, height) / max(eye_h, eye_w)
        overlay = overlay.resize((max(1, round(eye_w * scale)), max(1, round(eye_h * scale))), Image.BILINEAR)
    buffer = io.BytesIO()
    overlay.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def jpeg_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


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
        original_jpeg    the photo cropped to the eye, same framing as the heatmap
        referable        refer-or-not advice with its validated performance,
                         or None if the model has no card
        quality_warnings plain-language photo-quality warnings (may be empty)
    """
    session = load_model()
    with timing.stage("photo"):
        image = Image.open(image_path).convert("RGB")
    with timing.stage("cls_prep"):
        model_input = to_model_input(view := classifier_view(image, _input_size))
    with timing.stage("classifier"):
        logits, cams = session.run(None, {"image": model_input})
    probabilities = softmax(logits[0])
    pred_idx      = int(probabilities.argmax())
    predicted     = CLASS_NAMES[pred_idx]
    with timing.stage("heatmap"):
        heatmap = render_heatmap(view, cams[0, pred_idx], eye_shape(image) if _input_size != 224 else None)
    with timing.stage("eye_crop"):
        original = jpeg_bytes(eye_display(image) if _input_size != 224 else Image.fromarray(view))
    with timing.stage("quality"):
        warnings = warnings_for(image)

    return {
        "predicted_class": predicted,
        "label":           CLASS_LABELS[predicted],
        "confidence":      round(float(probabilities[pred_idx]) * 100, 1),
        "all_scores":      {CLASS_NAMES[i]: round(float(p) * 100, 1) for i, p in enumerate(probabilities)},
        "description":     CLASS_DESCRIPTIONS[predicted],
        "color":           CLASS_COLORS[predicted],
        "heatmap_jpeg":    heatmap,
        "original_jpeg":   original,
        "referable":        referral(probabilities),
        "quality_warnings": warnings,
    }
