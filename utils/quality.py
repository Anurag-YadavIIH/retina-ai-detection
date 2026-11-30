# utils/quality.py
#
# Photo checks, in two parts:
#
#   fundus_problem(image)  Is this a retinal (fundus) photo at all? If not,
#                          the app does not show a grade unless the user asks
#                          for one anyway: the models answer every input with
#                          a grade, and a bamboo forest once came back as
#                          "Proliferative DR, refer to a specialist".
#   warnings_for(image)    Quality warnings shown next to the result (very
#                          dark, blurred). They never block a prediction.
#
# Every threshold was set on measured photos: 81 IDRiD fundus photos and one
# more from scikit-image (none may trigger), degraded copies of them, and 13
# photos that are not of a retina (each must fail at least one test).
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

# Is it a fundus photo? A fundus camera shows the retina as a round,
# orange-red disc on a black background. Measured:
#   corner brightness (0-255)  82 fundus photos 0 to 2.3; not-retina photos 13
#                              to 255 (bamboo 45, a rocket at night 32)
#   red / green inside the eye 82 fundus photos 1.65 to 3.15; not-retina photos
#                              0.82 to 1.84 (bamboo 0.82, a cup of coffee 1.84)
# Every not-retina photo fails at least one test, most fail two. Already
# filtered images (the Ben Graham-filtered Kaggle set: grey corners 127 to
# 137, red/green about 1.05) fail too: the current model was trained on
# ordinary photos.
MAX_CORNER_BRIGHTNESS = 30
MIN_RED_GREEN         = 1.3
NOT_FUNDUS = ("This does not look like a colour photo of the retina (a fundus photo): "
              "an orange-red, round view of the back of the eye on a dark background. "
              "Images that were already filtered or enhanced are not suitable either.")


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


def fundus_measure(image):
    """Corner brightness of the whole picture and red/green ratio inside the eye (see the thresholds above)."""
    small = image.convert("RGB")
    small.thumbnail((512, 512))
    rgb = np.asarray(small)
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    h, w = lum.shape
    ch, cw = max(2, h // 12), max(2, w // 12)
    corners = np.concatenate([lum[:ch, :cw].ravel(), lum[:ch, -cw:].ravel(),
                              lum[-ch:, :cw].ravel(), lum[-ch:, -cw:].ravel()])
    eye = crop_to_fundus(rgb).astype(np.float32)
    inside = eye @ np.array([0.299, 0.587, 0.114], dtype=np.float32) > 12
    red, green = (eye[..., k][inside].mean() if inside.any() else 0.0 for k in (0, 1))
    return {"corner_brightness": float(np.median(corners)), "red_green": float(red / (green + 1e-6))}


def fundus_problem(image):
    """None if the picture looks like a fundus photo, otherwise a plain-language reason."""
    m = fundus_measure(image)
    q = measure(image)
    if (m["corner_brightness"] > MAX_CORNER_BRIGHTNESS or m["red_green"] < MIN_RED_GREEN
            or q["eye_fraction"] < 0.2 or q["redness"] < MIN_REDNESS):
        return NOT_FUNDUS
    return None


def warnings_for(image):
    """Plain-language warnings for the user; an empty list means none."""
    m = measure(image)
    out = []
    problem = fundus_problem(image)
    if problem:      # only reached when the user asked for a grade anyway
        out.append(problem + " The result may be meaningless.")
    if m["brightness"] < MIN_BRIGHTNESS:
        out.append("The photo is very dark, which can hide lesions.")
    if m["sharpness"] < MIN_SHARPNESS:
        out.append("The photo looks blurred, which can hide small lesions.")
    return out
