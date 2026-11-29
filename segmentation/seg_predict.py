# segmentation/seg_predict.py
#
# Inference-only wrapper around the hard-exudate U-Net, for use by the Flask
# app (app.py). Served with ONNX Runtime, like the classifier in predict.py,
# so the web server never has to import PyTorch. model/exudate_unet.onnx is
# generated from the trained checkpoint by export_onnx.py, and its 8-bit copy
# model/exudate_unet_int8.onnx by quantize_unet.py. The 8-bit copy is served
# when present: about twice as fast, Dice 0.677 vs 0.678 on the IDRiD test set.
#
# This feature is best-effort and MUST NOT break the classifier + heatmap
# app if segmentation is disabled, the model file is missing, or anything
# here fails. Every public function returns None instead of raising.

import io
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from utils.fundus import fundus_box
from utils import timing
from utils.runtime import ort_threads

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# The input size is read from the model file when it loads (512 for the
# original model, 1024 for one retrained on Kaggle), so a retrained model
# drops in without code changes. 512 is only the fallback.
DEFAULT_IMAGE_SIZE = 512
_image_size = DEFAULT_IMAGE_SIZE

# Same ImageNet statistics as the training pipeline (seg_dataset.py).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FULL_MODEL_PATH = PROJECT_ROOT / "model" / "exudate_unet.onnx"
INT8_MODEL_PATH = PROJECT_ROOT / "model" / "exudate_unet_int8.onnx"
MODEL_PATH   = INT8_MODEL_PATH if INT8_MODEL_PATH.is_file() else FULL_MODEL_PATH

# Semi-transparent orange for the lesion overlay, visually distinct from
# the heatmap's blue-green-yellow-red colour map.
OVERLAY_COLOR = (255, 165, 0)
OVERLAY_ALPHA = 0.45

# The overlay is written at most this many pixels on its long side. Fundus
# cameras produce photos around 4288x2848; building a full-resolution
# overlay in floating point took about 780 MB for one such photo, which on
# its own exceeds the free server's 512 MB. Nobody views it larger than a
# browser panel, and the lesion area is measured on the model-size mask anyway.
MAX_OVERLAY_SIDE = 1024


# ─────────────────────────────────────────────
# MODEL LOADER  (load once, reuse for every request)
# ─────────────────────────────────────────────

_session = None
_load_attempted = False


def load_seg_model():
    """
    Load the U-Net once and cache it. Returns None (never raises) if
      - ENABLE_SEGMENTATION is set to anything other than "true"
      - the model file is missing
      - loading fails for any reason
    The None result is cached too, so the check runs once per process.
    """
    global _session, _load_attempted, _image_size

    if _load_attempted:
        return _session
    _load_attempted = True

    enabled = os.environ.get("ENABLE_SEGMENTATION", "true").strip().lower() == "true"
    if not enabled:
        print("Segmentation disabled (ENABLE_SEGMENTATION != true): classifier-only mode.")
        return None

    if not MODEL_PATH.is_file():
        print(f"Segmentation model not found at {MODEL_PATH}: classifier-only mode. "
              f"Generate it with: python export_onnx.py")
        return None

    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ort_threads()   # see utils/runtime.py
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False   # lower peak memory on a 512 MB box
        _session = ort.InferenceSession(str(MODEL_PATH), opts,
                                        providers=["CPUExecutionProvider"])
        height = _session.get_inputs()[0].shape[2]
        _image_size = height if isinstance(height, int) and height > 0 else DEFAULT_IMAGE_SIZE
        print(f"Segmentation model loaded from {MODEL_PATH} ({_image_size}x{_image_size} input)")
    except Exception as e:
        print(f"Failed to load segmentation model ({e}): classifier-only mode.")
        _session = None

    return _session


# ─────────────────────────────────────────────
# INFERENCE + OVERLAY
# ─────────────────────────────────────────────

def segment_exudates(image_path):
    """
    Run hard-exudate segmentation on one image.

    Returns {"overlay_jpeg": bytes, "lesion_area_pct": float} on success
    (the overlay is cropped to the eye; the area is a share of the eye),
    or None if segmentation is disabled or unavailable, or if anything goes
    wrong. Never raises, and writes nothing to disk, so the app also runs on
    serverless hosts with a read-only filesystem.
    """
    with timing.stage("seg_load"):
        session = load_seg_model()
    if session is None:
        return None

    try:
        with timing.stage("seg_photo"):
            image = Image.open(image_path).convert("RGB")

        # Same preprocessing as training: bilinear resize to the model's
        # square input size, scale to 0-1, ImageNet normalisation.
        with timing.stage("seg_prep"):
            small  = image.resize((_image_size, _image_size), Image.BILINEAR)
            pixels = (np.asarray(small, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            model_input = pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

        with timing.stage("unet"):
            logits = session.run(None, {"image": model_input})[0][0, 0]   # [size, size]
        with timing.stage("overlay"):
            # sigmoid(logit) > 0.5 is the same test as logit > 0
            pred_mask_small = (logits > 0).astype(np.float32)

            # Display copy of the photo, capped in size, aspect ratio kept.
            display = image.copy()
            display.thumbnail((MAX_OVERLAY_SIDE, MAX_OVERLAY_SIDE), Image.BILINEAR)

            # Resize the binary mask to the display size with NEAREST, never
            # blur a mask (same rule as the training pipeline).
            mask_img = Image.fromarray((pred_mask_small * 255).astype(np.uint8))
            mask_display = mask_img.resize(display.size, resample=Image.NEAREST)

            # Crop both to the eye, the same framing as the other two panels.
            top, bottom, left, right = fundus_box(np.asarray(display))
            display = display.crop((left, top, right, bottom))
            mask_display = mask_display.crop((left, top, right, bottom))

            # Lesion area as a share of the eye (pixels brighter than the dark
            # border), not of the whole picture with its border.
            eye = np.asarray(display.convert("L")) > 12
            lesion = (np.asarray(mask_display) > 127) & eye
            lesion_area_pct = float(lesion.sum() / max(eye.sum(), 1) * 100)

            # Inside the mask: photo * (1 - alpha) + orange * alpha. Outside: photo.
            tinted  = Image.blend(display, Image.new("RGB", display.size, OVERLAY_COLOR), OVERLAY_ALPHA)
            overlay = Image.composite(tinted, display, mask_display)

            buffer = io.BytesIO()
            overlay.save(buffer, format="JPEG", quality=90)

        return {
            "overlay_jpeg":    buffer.getvalue(),
            "lesion_area_pct": round(lesion_area_pct, 2),
        }

    except Exception as e:
        print(f"Segmentation inference failed for {image_path} ({e}): skipping.")
        return None
