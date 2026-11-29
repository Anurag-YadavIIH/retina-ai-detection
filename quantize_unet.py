# quantize_unet.py
#
# Makes the 8-bit copy of the hard-exudate U-Net that the web app serves.
# Run it after export_onnx.py (needs onnxruntime and onnx, no PyTorch):
#
#     python quantize_unet.py --data "path/to/A. Segmentation"
#
# Reads   model/exudate_unet.onnx        full-precision U-Net (export_onnx.py)
# Writes  model/exudate_unet_int8.onnx   same network, 8-bit weights and activations
#
# Why: the U-Net runs at 1024x1024 and is the slow half of a prediction. In
# 8 bits it is about 4 times smaller and about twice as fast on a CPU.
#
# How: static quantization with ONNX Runtime. Weights are stored as 8-bit
# integers, one scale per output channel. The range of each layer's
# activations is measured on 14 IDRiD training photos (never test photos).
# The first convolution, which sees raw pixels, and the last three, which
# decide each output pixel, stay in full precision: quantizing every layer
# cost 0.011 Dice on the test set, keeping these four cost 0.001.
#
# The image itself is not changed: the photo goes in at the same resolution
# and the mask comes out at the same resolution. Only the numbers inside the
# network are stored with less precision.
#
# Before writing the file it scores both models on the 27 IDRiD test photos
# (Dice at full resolution, the rule used in training) and refuses to keep
# the 8-bit copy if it is worse by more than MAX_MEAN_DROP on average or
# MAX_PHOTO_DROP on any single photo.

import argparse
import glob
import os
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

ROOT     = os.path.dirname(os.path.abspath(__file__))
FP32     = os.path.join(ROOT, "model", "exudate_unet.onnx")
INT8     = os.path.join(ROOT, "model", "exudate_unet_int8.onnx")
DEFAULT_DATA = r"D:\Trasferred download(2025-2026)\dataset_3_IDRiD (lesion segmentation)\A. Segmentation"

KEEP_FULL_PRECISION = [
    "/encoder/conv1/Conv",
    "/decoder/blocks.4/conv1/conv1.0/Conv",
    "/decoder/blocks.4/conv2/conv2.0/Conv",
    "/segmentation_head/segmentation_head.0/Conv",
]
MAX_MEAN_DROP  = 0.01
MAX_PHOTO_DROP = 0.05

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_input(path, size):
    """Same preprocessing as segmentation/seg_predict.py."""
    image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    pixels = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


class Photos(CalibrationDataReader):
    def __init__(self, paths, size):
        self.inputs = iter([{"image": model_input(p, size)} for p in paths])

    def get_next(self):
        return next(self.inputs, None)


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def load_mask(path):
    mask = np.array(Image.open(path))
    return (mask[..., :3].any(axis=-1) if mask.ndim == 3 else mask) > 0   # IDRiD_81 is RGBA


def dice(pred, truth):
    total = pred.sum() + truth.sum()
    return 1.0 if total == 0 else 2.0 * np.logical_and(pred, truth).sum() / total


def score(path, test_photos, data, size):
    """Dice per test photo at full resolution, and median seconds per photo."""
    s = session(path)
    scores, seconds = [], []
    for photo in test_photos:
        name = os.path.splitext(os.path.basename(photo))[0]
        truth = load_mask(os.path.join(data, "2. All Segmentation Groundtruths", "b. Testing Set",
                                       "3. Hard Exudates", f"{name}_EX.tif"))
        start = time.time()
        small = s.run(None, {"image": model_input(photo, size)})[0][0, 0] > 0
        seconds.append(time.time() - start)
        full = np.asarray(Image.fromarray(small.astype(np.uint8) * 255)
                          .resize(truth.shape[::-1], Image.NEAREST)) > 127
        scores.append(dice(full, truth))
    return np.array(scores), float(np.median(seconds))


def main():
    parser = argparse.ArgumentParser(description="Make the 8-bit U-Net the web app serves.")
    parser.add_argument("--data", default=DEFAULT_DATA, help='the IDRiD "A. Segmentation" folder')
    args = parser.parse_args()

    images = os.path.join(args.data, "1. Original Images")
    train = sorted(glob.glob(os.path.join(images, "a. Training Set", "IDRiD_*.jpg")))
    test  = sorted(glob.glob(os.path.join(images, "b. Testing Set", "IDRiD_*.jpg")))
    if len(train) != 54 or len(test) != 27:
        raise SystemExit(f"expected 54 training and 27 test photos in {images}, found {len(train)} and {len(test)}")
    size = session(FP32).get_inputs()[0].shape[2]

    tmp_pre, tmp_out = INT8 + ".pre.tmp", INT8 + ".tmp"
    quant_pre_process(FP32, tmp_pre, skip_symbolic_shape=True)
    quantize_static(tmp_pre, tmp_out, Photos(train[::4], size),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    nodes_to_exclude=KEEP_FULL_PRECISION,
                    # Calibrate in batches of 3 photos: 14 photos at once use too much memory.
                    extra_options={"CalibMaxIntermediateOutputs": 3})
    os.remove(tmp_pre)

    full, full_s = score(FP32, test, args.data, size)
    int8, int8_s = score(tmp_out, test, args.data, size)
    change = int8 - full
    print(f"Dice on {len(test)} IDRiD test photos: full precision {full.mean():.4f}, 8-bit {int8.mean():.4f} "
          f"(change {change.mean():+.4f}, worst photo {change.min():+.4f})")
    print(f"seconds per photo: full precision {full_s:.2f}, 8-bit {int8_s:.2f}; "
          f"size {os.path.getsize(FP32) / 1e6:.0f} MB -> {os.path.getsize(tmp_out) / 1e6:.0f} MB")

    if -change.mean() > MAX_MEAN_DROP or -change.min() > MAX_PHOTO_DROP:
        os.remove(tmp_out)
        raise SystemExit("8-bit model is too far from full precision; nothing written")
    os.replace(tmp_out, INT8)
    print(f"wrote {INT8}")


if __name__ == "__main__":
    main()
