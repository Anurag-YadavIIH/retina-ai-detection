# utils/quality.py
#
# Simple photo-quality checks shown as warnings next to the result. They do
# not block a prediction: the model still runs, but the user is told when a
# photo does not look like what the model was trained on. Thresholds were
# set on real IDRiD fundus photos (none should trigger) and on deliberately
# degraded copies (blurred, darkened, greyscale, filtered, random noise).
# No PyTorch or OpenCV import, so the web server stays small.

import numpy as np
from PIL import Image

from utils.fundus import crop_to_fundus

# Warn below these values (see measure() for what each one means). Measured
# on the 81 IDRiD photos: redness at least 0.26, brightness at least 58,
# sharpness at least 3.98. Degraded copies: greyscale and filtered images
# redness 0.05 or less; darkened to 25-40% brightness 19 to 48; blurred
# (radius 6 or 12 at 2048 px) sharpness 1.2 to 1.6.
MIN_REDNESS   = 0.12    # colour fundus photos are orange-red: red well above blue
MIN_BRIGHTNESS = 35     # mean brightness of the eye, 0 to 255
MIN_SHARPNESS = 2.5     # detail left in the eye after removing smooth shading


def measure(image, size=512):
    """Quality measurements of the eye region, on a size x size view."""
    eye = crop_to_fundus(np.asarray(image.convert("RGB")))
    view = np.asarray(Image.fromarray(eye).resize((size, size), Image.BILINEAR)).astype(np.float32)
    lum = view @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    inside = lum > 12                                  # ignore the dark border around the eye
    if inside.mean() < 0.2:
        return {"eye_fraction": float(inside.mean()), "redness": 0.0, "brightness": float(lum.mean()), "sharpness": 0.0}
    r, g, b = (view[..., k][inside].mean() for k in range(3))
    redness = (r - b) / (r + g + b + 1e-6)
    # Sharpness: standard deviation of a Laplacian of the green channel (where
    # vessels and lesions show best), inside the eye and away from its edge.
    green = view[..., 1]
    lap = 4 * green[1:-1, 1:-1] - green[:-2, 1:-1] - green[2:, 1:-1] - green[1:-1, :-2] - green[1:-1, 2:]
    core = inside[1:-1, 1:-1] & inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:]
    sharpness = float(lap[core].std()) if core.any() else 0.0
    return {"eye_fraction": float(inside.mean()), "redness": float(redness),
            "brightness": float(lum[inside].mean()), "sharpness": sharpness}


def warnings_for(image):
    """Plain-language warnings for the user; an empty list means none."""
    m = measure(image)
    out = []
    if m["eye_fraction"] < 0.2 or m["redness"] < MIN_REDNESS:
        out.append("This does not look like a colour photo of the retina, so the result may be meaningless.")
    if m["brightness"] < MIN_BRIGHTNESS:
        out.append("The photo is very dark, which can hide lesions.")
    if m["sharpness"] < MIN_SHARPNESS:
        out.append("The photo looks blurred, which can hide small lesions.")
    return out
