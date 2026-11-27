# export_onnx.py
#
# Turns trained PyTorch checkpoints into the ONNX files the web app serves.
# Needs the dev requirements (PyTorch). The Kaggle notebooks already export
# ONNX files; this script is for re-exporting a checkpoint locally:
#
#     python export_onnx.py
#     python export_onnx.py --classifier model/retina_model_weighted.pth --unet model/exudate_unet_fold4.pth
#
# Defaults: the current models (v3.1 classifier, 1024 U-Net) when their
# checkpoints are in model/, otherwise the original ones. Architecture and
# input size are read from each checkpoint.
#
# Writes:
#     model/classifier_cam.onnx   ResNet grader, plus a heatmap per class
#     model/exudate_unet.onnx     hard-exudate U-Net
#
# Before keeping each file it compares the ONNX output with PyTorch on a
# sample image, and checks the built-in heatmap against a gradient-based
# Grad-CAM. A file that disagrees is not written.

import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from utils.fundus import classifier_view, to_model_input

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "segmentation"))
from seg_model import build_unet  # noqa: E402

def first_existing(*names):
    paths = [os.path.join(ROOT, "model", n) for n in names]
    return next((p for p in paths if os.path.isfile(p)), paths[-1])

CLASSIFIER_PTH  = first_existing("retina_model_aptos_resnet50_512.pth", "retina_model_weighted.pth")
CLASSIFIER_ONNX = os.path.join(ROOT, "model", "classifier_cam.onnx")
UNET_PTH        = first_existing("exudate_unet_1024.pth", "exudate_unet_fold4.pth")
UNET_ONNX       = os.path.join(ROOT, "model", "exudate_unet.onnx")
SAMPLE_IMAGE    = os.path.join(ROOT, "public", "static", "sample_images", "idrid_55.jpg")
NUM_CLASSES     = 5


def load_checkpoint(path):
    return torch.load(path, map_location="cpu")


def state_dict_from(path):
    checkpoint = load_checkpoint(path)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def classifier_arch_and_size(path):
    """Kaggle checkpoints store the architecture and input size; the original
    checkpoints predate those fields and are ResNet18 at 224."""
    checkpoint = load_checkpoint(path)
    if isinstance(checkpoint, dict):
        return checkpoint.get("arch", "resnet18"), int(checkpoint.get("image_size", 224))
    return "resnet18", 224


def unet_input_size(path):
    """The square input size the U-Net was trained at, stored in checkpoints
    from the Kaggle notebook. The original checkpoint predates that field: 512."""
    checkpoint = load_checkpoint(path)
    if isinstance(checkpoint, dict):
        return int(checkpoint.get("image_size", 512))
    return 512


def export(model, example, path, output_names):
    """torch.onnx.export into a temporary file; the caller keeps it only after checks pass."""
    tmp = path + ".tmp"
    kwargs = dict(input_names=["image"], output_names=output_names, opset_version=17)
    try:
        torch.onnx.export(model, example, tmp, dynamo=False, **kwargs)
    except TypeError:   # PyTorch versions before the dynamo exporter existed
        torch.onnx.export(model, example, tmp, **kwargs)
    return tmp


class ClassifierWithCAM(nn.Module):
    """
    A ResNet that returns its class logits and a class activation map (CAM)
    for every class, from a single forward pass.

    The network ends in global average pooling and one linear layer, so the
    gradient of a class score with respect to the last block's feature maps
    is that class's linear-layer weight divided by the map size, the same at
    every position. Grad-CAM at that layer is therefore exactly
    relu(sum_k w[c, k] * A_k), normalised; no backward pass is needed.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        feats  = n.layer4(n.layer3(n.layer2(n.layer1(x))))              # [B, K, H/32, W/32]
        logits = n.fc(torch.flatten(n.avgpool(feats), 1))               # [B, 5]
        cams   = torch.relu(torch.einsum("ck,bkhw->bchw", n.fc.weight, feats))
        return logits, cams                                             # cams: [B, 5, H/32, W/32]


def gradcam_reference(net, x, class_idx):
    """Standard gradient-based Grad-CAM at the output of layer4, for checking."""
    store = {}
    hook = net.layer4.register_forward_hook(lambda m, i, o: store.setdefault("a", o))
    x = x.clone().requires_grad_(True)
    score = net(x)[0, class_idx]
    hook.remove()
    acts = store["a"]
    grads = torch.autograd.grad(score, acts)[0]
    cam = torch.relu((grads.mean(dim=(2, 3), keepdim=True) * acts).sum(1))[0]
    return cam.detach().numpy()


def normalise(a):
    return a / a.max() if a.max() > 0 else a


def export_classifier():
    arch, size = classifier_arch_and_size(CLASSIFIER_PTH)
    print(f"classifier: exporting {os.path.basename(CLASSIFIER_PTH)} ({arch}, {size}x{size})")
    net = getattr(models, arch)(weights=None)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    net.load_state_dict(state_dict_from(CLASSIFIER_PTH))
    net.eval()
    wrapped = ClassifierWithCAM(net).eval()

    # Same preparation as the app (utils/fundus.py), so the check uses real input.
    view = classifier_view(Image.open(SAMPLE_IMAGE).convert("RGB"), size)
    x = torch.from_numpy(to_model_input(view))
    tmp = export(wrapped, x, CLASSIFIER_ONNX, ["logits", "cams"])

    with torch.no_grad():
        ref_logits, ref_cams = wrapped(x)
    onnx_logits, onnx_cams = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).run(
        None, {"image": x.numpy()})

    pred = int(ref_logits.argmax())
    logit_diff = float(np.abs(onnx_logits - ref_logits.numpy()).max())
    cam_vs_gradcam = float(np.abs(normalise(onnx_cams[0, pred])
                                  - normalise(gradcam_reference(net, x, pred))).max())
    print(f"classifier: max logit difference ONNX vs PyTorch = {logit_diff:.2e}")
    print(f"classifier: built-in heatmap vs gradient Grad-CAM = {cam_vs_gradcam:.2e}")

    if logit_diff > 1e-2 or int(onnx_logits.argmax()) != pred or cam_vs_gradcam > 1e-3:
        os.remove(tmp)
        sys.exit("classifier export does not match PyTorch; nothing written")
    os.replace(tmp, CLASSIFIER_ONNX)
    print(f"wrote {CLASSIFIER_ONNX}")


def export_unet():
    net = build_unet(pretrained=False)
    net.load_state_dict(state_dict_from(UNET_PTH))
    net.eval()

    # The app reads this size back from the ONNX file (seg_predict.py).
    size = unet_input_size(UNET_PTH)
    print(f"U-Net: exporting {os.path.basename(UNET_PTH)} at {size}x{size}")
    image = Image.open(SAMPLE_IMAGE).convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(
        ((np.asarray(image, dtype=np.float32) / 255.0
          - np.array([0.485, 0.456, 0.406], dtype=np.float32))
         / np.array([0.229, 0.224, 0.225], dtype=np.float32)).transpose(2, 0, 1)
    ).unsqueeze(0)
    tmp = export(net, x, UNET_ONNX, ["logits"])

    with torch.no_grad():
        ref_mask = (net(x) > 0).numpy()
    onnx_mask = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).run(
        None, {"image": x.numpy()})[0] > 0

    agreement = float((ref_mask == onnx_mask).mean())
    print(f"U-Net: mask pixels agreeing ONNX vs PyTorch = {agreement * 100:.4f}%")

    if agreement < 0.999:
        os.remove(tmp)
        sys.exit("U-Net export does not match PyTorch; nothing written")
    os.replace(tmp, UNET_ONNX)
    print(f"wrote {UNET_ONNX}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export checkpoints to the ONNX files the app serves.")
    parser.add_argument("--classifier", help=f"classifier checkpoint (default: {os.path.relpath(CLASSIFIER_PTH, ROOT)})")
    parser.add_argument("--unet", help=f"U-Net checkpoint (default: {os.path.relpath(UNET_PTH, ROOT)})")
    args = parser.parse_args()
    if args.classifier:
        CLASSIFIER_PTH = os.path.abspath(args.classifier)
    if args.unet:
        UNET_PTH = os.path.abspath(args.unet)
    os.chdir(ROOT)
    export_classifier()
    export_unet()
