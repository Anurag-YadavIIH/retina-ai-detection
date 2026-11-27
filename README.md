# Retinal Disease Detection AI

An end-to-end healthcare AI project with two capabilities built on retinal
fundus images: **diabetic retinopathy (DR) severity grading** with Grad-CAM
explainability, and **hard-exudate lesion segmentation**.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-training-red)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-serving-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Live Demo

[retina-ai-detection.onrender.com](https://retina-ai-detection.onrender.com)

Both models are served with ONNX Runtime rather than PyTorch. The server
peaks at about 425 MB with a full-size fundus photo, against more than 1 GB
when it served the same models with PyTorch (see
[Serving](#serving-why-onnx-runtime)), so the app fits free hosting tiers.
It keeps no uploaded images: each photo is analysed from a temporary file
that is deleted before the response is sent.

The same code deploys to Vercel (`vercel.json`) or Render (`Procfile`,
`render.yaml`); see [Deployment](#deployment).

---

## Sample Retina Images

Download one and upload it to the demo:

- [Healthy retina](public/static/sample_images/Healthy.png)
- [Mild diabetic retinopathy](public/static/sample_images/Mild.png)
- [Severe diabetic retinopathy](public/static/sample_images/Severe.png)

## Overview

Diabetic retinopathy (DR) is a leading cause of blindness worldwide, and
early detection is critical. This project has two capabilities:

1. **DR severity grading** — five-class classification (No DR / Mild /
   Moderate / Severe / Proliferative) via transfer learning on ResNet18,
   with Grad-CAM heatmaps so predictions are explainable rather than a
   black box.
2. **Hard-exudate lesion segmentation** — a U-Net (ResNet34 encoder,
   ImageNet-pretrained, via `segmentation-models-pytorch`) trained on the
   IDRiD dataset to pixel-localize hard exudates, one specific DR lesion
   type. This is a newer, smaller-data capability than the classifier —
   see [Segmentation Results](#segmentation-results) for exactly how much
   data and how it was validated.

Segmentation is gated behind an `ENABLE_SEGMENTATION` environment variable
(defaults to `true`) and degrades gracefully: if it's set to `false`, the
checkpoint is missing, or anything in the segmentation path raises, the app
falls back to classifier + Grad-CAM only — segmentation never breaks the
core app. See [Segmentation feature flag](#segmentation-feature-flag).

## Features

- Upload retinal fundus images via drag-and-drop web interface
- Five-class DR severity classification with confidence score and
  per-class probability bars
- Grad-CAM heatmap overlay showing which retinal regions influenced the
  classifier's prediction
- Hard-exudate segmentation overlay showing predicted lesion pixels, plus
  lesion area as a percentage of the image (when segmentation is enabled)
- Medical disclaimer and responsible AI design, including an explicit note
  that segmentation covers hard exudates only

## Architecture

**DR severity grading:**

```
User uploads image
      │
      ▼
Flask backend (app.py)
      │
      ▼
Preprocessing (predict.py, same steps as utils/preprocess.py)
  - Resize to 256×256, centre-crop 224×224
  - ImageNet normalisation
      │
      ▼
ResNet18 (transfer learning), served with ONNX Runtime
      │
      ├── Softmax → class probabilities + confidence
      │
      └── Class activation map, computed in the same forward pass
          (equal to Grad-CAM at the last ResNet block) → heatmap
          drawn over the 224×224 crop the model actually saw
            │
            ▼
     Results rendered in browser
```

**Hard-exudate segmentation** (runs alongside the classifier, best-effort):

```
Same uploaded image
      │
      ▼
segmentation/seg_predict.py
  - Resize to 512×512 (bilinear), ImageNet normalisation
      │
      ▼
U-Net, ResNet34 encoder, served with ONNX Runtime
      │
      ▼
Sigmoid + threshold 0.5 → binary mask → lesion area %
      │
      ▼
Resize mask to the display image, at most 1024 px on its long side
(nearest-neighbour, never blur a binary mask) → semi-transparent overlay
```

## Tech Stack

| Component | Technology |
|---|---|
| DR classifier | ResNet18 (transfer learning, ImageNet), trained in PyTorch |
| Explainability | Grad-CAM, computed in-graph as a class activation map |
| Serving | ONNX Runtime 1.22 (models exported by `export_onnx.py`) |
| Segmentation model | U-Net, ResNet34 encoder (`segmentation-models-pytorch`) |
| Web framework | Flask 3.0 |
| Image processing | OpenCV, Pillow |
| Frontend | HTML5, CSS3, vanilla JavaScript |
| Classifier dataset | Kaggle Diabetic Retinopathy (2,750 images) |
| Segmentation dataset | IDRiD Segmentation subset (81 images, hard exudates) |
| Deployment | Vercel or Render (free tiers) |

## Classifier Results

Evaluated with [`evaluate.py`](evaluate.py) on the held-out validation split
(550 images, the same 80/20 `random_split` with seed 42 that `train.py`
uses). Two checkpoints were evaluated this way — `model/retina_model.pth`
(baseline) and `model/retina_model_weighted.pth` (class-weighted loss) — and
their raw numbers are in [`evaluation_results.json`](evaluation_results.json)
and [`evaluation_results_weighted.json`](evaluation_results_weighted.json)
respectively.

**The weighted model is what's deployed** (`predict.py`'s `MODEL_PATH`).
See [Class-imbalance experiment](#class-imbalance-experiment-baseline-vs-weighted-loss)
below for why.

### Why not accuracy?

DR grading is a 5-class *ordinal* problem with a heavily imbalanced class
distribution — most images are No DR or Moderate, and Severe/Proliferative
are rare. Plain accuracy rewards a model for doing well on the majority
classes while ignoring the rare, clinically urgent ones (a model that never
once predicts Severe DR can still post a respectable accuracy number). So
this project reports **referable-DR sensitivity/specificity, ROC-AUC,
PR-AUC**, and **quadratic-weighted Cohen's kappa** (the standard metric for
ordinal DR grading) as the primary results, with accuracy included only as
supporting context.

### Referable-DR screening (deployed model: weighted)

"Referable" = Moderate DR, Severe DR, or Proliferative DR (i.e. anything
beyond mild/no disease that should prompt an ophthalmology referral). The
operating threshold was chosen to hit at least 90% sensitivity.

| Metric | Value |
|---|---|
| Sensitivity @ threshold | 90.1% |
| Specificity @ threshold | 77.3% |
| ROC-AUC | 0.911 |
| PR-AUC | 0.897 |
| Operating threshold | 0.519 |
| Referable-DR prevalence (val set) | 49.6% |

![ROC and PR curves (weighted model)](public/static/roc_pr_curves_weighted.png)

### Ordinal grading performance (deployed model: weighted)

| Metric | Value |
|---|---|
| **Quadratic-weighted Cohen's kappa** | **0.653** |
| Overall accuracy (context only, not the primary metric) | 63.3% |

Quadratic-weighted kappa is computed against the true clinical severity
order (No DR &lt; Mild &lt; Moderate &lt; Severe &lt; Proliferative), not
the alphabetical index order the model was trained with — see the note
in [`utils/preprocess.py`](utils/preprocess.py) about `CLASS_NAMES`.

### Per-class precision / recall / F1 (deployed model: weighted)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No DR (Healthy) | 0.827 | 0.914 | 0.868 | 209 |
| Mild DR | 0.574 | 0.397 | 0.470 | 68 |
| Moderate DR | 0.558 | 0.617 | 0.586 | 180 |
| Severe DR | 0.203 | 0.293 | 0.240 | 41 |
| Proliferative DR | 0.500 | 0.135 | 0.212 | 52 |

![Confusion matrix (weighted model)](public/static/confusion_matrix_weighted.png)

**Honest take:** class-weighting fixed the worst failure (Severe DR going
completely undetected) but didn't make the model uniformly better — it's a
genuine tradeoff, not a free win. No DR, Mild DR, and especially Moderate DR
(F1 0.673 → 0.586) all got a bit worse, and Proliferative DR recall actually
dropped slightly too (17.3% → 13.5%). Severe and Proliferative DR remain the
weakest classes by a wide margin, which tracks with them having the least
training data (Severe: 190 images, Proliferative: 290, vs. 900–1000 for
Moderate/No DR) and symptom overlap with Moderate DR. As a 5-way grading
tool this model still shouldn't be trusted to reliably distinguish Severe
from Proliferative DR.

### Class-imbalance experiment: baseline vs. weighted loss

The baseline model was trained with plain `CrossEntropyLoss`. Because
Severe DR and Proliferative DR are the rarest classes in the training data,
the baseline learned to essentially never predict Severe DR at all — a
structural blind spot on one of the two most urgent grades. `train.py` was
updated to compute inverse-frequency class weights from the training set
and pass them into `CrossEntropyLoss(weight=...)` (see
[`train.py`](train.py)); everything else (architecture, epochs, learning
rate, split, seed) was held constant so class weighting was the only
variable.

| Metric | Baseline | Weighted | Change |
|---|---|---|---|
| Overall accuracy | **68.6%** | 63.3% | worse |
| Quadratic-weighted kappa | **0.675** | 0.653 | worse |
| Severe DR F1 | 0.000 | **0.240** | fixed |
| Referable-DR sensitivity | 90.8% | 90.1% | ~unchanged |
| Referable-DR specificity | 79.8% | 77.3% | slightly worse |

The baseline scores higher on accuracy and marginally higher on kappa, but
it never predicted Severe DR as a class at all (F1 0.000) — every single
Severe DR case was misclassified as something else. The weighted model
detects Severe DR (F1 0.240) at essentially unchanged referable-DR
sensitivity (90.1% vs. 90.8% — both comfortably above the 90% target).
**For a screening tool, eliminating a structural blind spot on an urgent
grade outweighs a small aggregate-metric cost**, which is why the weighted
model is the one deployed, despite losing on the aggregate numbers.

| Reference | Value |
|---|---|
| Training epochs | 10 |
| Model size | ~45 MB |
| Inference time | ~0.3s (CPU) |

### Data quality check: duplicates in the Kaggle dataset

The Kaggle dataset contains repeated images, which can leak between the
training and validation splits and quietly inflate results. Checking every
image for pixel-identical copies found:

- **101 groups of duplicates** (110 duplicate pairs) among the 2,750 images.
- **25 validation images have an identical copy in the training split.**
- **21 groups (43 images) where identical images carry different grades**,
  mostly Moderate vs Proliferative (7) and Moderate vs Severe (5). No model
  can get all of these right, and they sit in exactly the weakest classes.

To measure the effect, the deployed model was re-scored with the 25 leaked
validation images removed:

| Metric | Reported (550 images) | Leak-free (525 images) |
|---|---|---|
| Quadratic-weighted kappa | 0.653 | 0.673 |
| Overall accuracy | 63.3% | 64.6% |
| Severe DR F1 | 0.240 | 0.247 |

The leak did **not** inflate the reported numbers; they are slightly
conservative. With only the final layer trained, the model has too little
capacity to memorise individual photos, and it got only 9 of the 25 leaked
images right.

## Segmentation Results

Hard-exudate segmentation, trained and evaluated on the
[IDRiD Segmentation subset](https://idrid.grand-challenge.org/) — 54 training
images, 27 held-out test images, hard exudates only (not microaneurysms,
haemorrhages, or soft exudates). Full pipeline: `segmentation/seg_dataset.py`
(data), `seg_model.py` (U-Net), `seg_losses.py` (BCE+Dice), `seg_train.py` /
`seg_train_kfold.py` (training), `seg_evaluate_test.py` (final evaluation).

### 5-fold cross-validation

The 54 training images were split 5-fold (`sklearn.model_selection.KFold`,
shuffled, seed 42), training a fresh U-Net per fold (max 100 epochs, early
stopping at 15 epochs without val-dice improvement):

| Metric | Value |
|---|---|
| **Dice** | **0.560 ± 0.059** |
| IoU | 0.407 ± 0.053 |

![5-fold CV results](segmentation/kfold_summary.png)

### Held-out test set (evaluated once)

The best-performing fold (Fold 4, val dice 0.649) was evaluated exactly once
on the 27-image IDRiD test set — untouched by any training or model
selection:

| Metric | Value |
|---|---|
| Mean Dice | 0.628 |
| Median Dice | 0.653 |
| Mean IoU | 0.475 |
| Best single image | Dice 0.809 |
| Worst single image | Dice 0.155 |

![Qualitative test results: best, median, and worst cases](segmentation/test_qualitative.png)

**Honest take — failure modes:** performance is uneven across images (best
0.809, worst 0.155), and the qualitative figure above shows why: the
dominant failure mode is **under-detection of faint or diffuse exudate
clusters**, not false positives painted onto clean retinas. This mirrors the
classifier's own weakness on rare severe grades — both models are better at
confirming an obvious finding than catching a subtle one. For a screening
aid, that asymmetry matters: a missed lesion (false negative) is a more
dangerous failure than a spurious one (false positive), since the former
means a real finding goes unflagged entirely.

**Methodology note — why 5-fold CV instead of a single split:** two early
training runs with a single 45/9 train/val split and "identical"
hyperparameters produced val dice of **0.628 and 0.526** — a 10-point swing
from run-to-run noise alone (unseeded randomness in decoder initialization,
augmentation, and batch ordering), which meant a single 9-image validation
split had error bars too wide to trust one number from. `seg_train.py` was
updated to fully seed every source of randomness (Python `random`, NumPy,
`torch`, `torch.cuda`, plus deterministic cuDNN), and `seg_train_kfold.py`
runs 5 independent folds to report a mean ± std rather than a single
point estimate.

**Data-quality note:** one test mask, `IDRiD_81_EX.tif`, is stored as RGBA
rather than palette-indexed like the other 26 test masks (a pre-existing
inconsistency in the IDRiD dataset itself). `seg_dataset.py` detects and
handles both encodings — see the comment in `IDRiDExudateDataset.__getitem__`.

## Limitations

- **Classifier:** trained on 2,750 images; Severe and Proliferative DR
  remain the weakest classes even after class weighting (see above). The
  dataset has duplicate images, some with conflicting grades (see
  [Data quality check](#data-quality-check-duplicates-in-the-kaggle-dataset)).
  Classifier metrics come from the validation split that also picked the
  best epoch, so there is no separate untouched test set for the classifier.
- **Segmentation:** only 54 training images total; hard exudates only (does
  not detect microaneurysms, haemorrhages, or soft exudates); 512×512
  input resolution was chosen to fit a 4GB GPU (GTX 1050), which limits
  fidelity on very small lesions relative to the original ~4288×2848
  fundus images.
- Neither model is clinically validated. **This is not a medical device**
  and must not be used for clinical diagnosis.

## Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Anurag-YadavIIH/retina-ai-detection.git
cd retina-ai-detection

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
#    Web app only (ONNX Runtime, same as the server; no PyTorch needed):
pip install -r requirements.txt
#    To train, evaluate or export models, add the dev requirements. For GPU
#    training, install a CUDA build of PyTorch from pytorch.org first, then:
pip install -r requirements-dev.txt

# 4. Download the DR classification dataset (requires Kaggle API key)
kaggle datasets download -d sachinkumar413/diabetic-retinopathy-dataset
unzip diabetic-retinopathy-dataset.zip -d dataset/

# 5. Train the classifier
python train.py

# 6. Export the trained models to ONNX for the web app
#    (checks the ONNX outputs against PyTorch before writing them)
python export_onnx.py

# 7. Run the web app
python app.py
# Visit http://localhost:5000

# 8. Run the tests
python -m pytest -q
```

### Segmentation setup (optional)

1. Download the **Segmentation** subset ("A. Segmentation") from the
   [IDRiD grand-challenge site](https://idrid.grand-challenge.org/) —
   there's no CLI download for this one, it's a manual download.
2. Point `DATA_ROOT` in [`segmentation/seg_dataset.py`](segmentation/seg_dataset.py)
   at wherever you extracted it.
3. Train with 5-fold cross-validation:
   ```bash
   python segmentation/seg_train_kfold.py
   ```
   This trains 5 folds (up to 100 epochs each, early stopping patience 15)
   and saves `model/exudate_unet_fold{1..5}.pth` plus
   `segmentation/kfold_results.json` / `kfold_summary.png`.
4. Run the final, one-time held-out test evaluation on whichever fold
   scored best:
   ```bash
   python segmentation/seg_evaluate_test.py
   ```
5. Run `python export_onnx.py`. It converts `model/exudate_unet_fold4.pth`
   (the best fold from this project's own run) into
   `model/exudate_unet.onnx`, which the app serves. If your best fold
   differs, change `UNET_PTH` in `export_onnx.py`.

#### Segmentation feature flag

Set `ENABLE_SEGMENTATION=false` to disable the segmentation panel entirely
(classifier + Grad-CAM keep working normally):

```bash
# PowerShell
$env:ENABLE_SEGMENTATION="false"; python app.py

# bash
ENABLE_SEGMENTATION=false python app.py
```

Segmentation also disables itself automatically (no crash, no broken UI) if
the model file is missing or loading/inference raises for any reason.

## Serving: why ONNX Runtime

The free hosting tier has 512 MB of RAM. Serving with PyTorch did not fit:
importing PyTorch alone took most of it, and the first prediction crashed the
server. The trained models are therefore exported to ONNX and served with
ONNX Runtime. Measured on the same machine under the production gunicorn
command, with a full-size 4288×2848 fundus photo:

| Serving setup | Peak memory |
|---|---|
| PyTorch, both models | over 1 GB |
| ONNX Runtime, both models | about 425 MB |
| ONNX Runtime, classifier only | about 280 MB |

`export_onnx.py` checks that the ONNX models reproduce PyTorch before it
writes them (identical predicted classes, logits within 1e-6, 100% of mask
pixels agreeing).

**The heatmap is computed without gradients.** ResNet18 ends in global
average pooling and one linear layer, so the gradient of a class score with
respect to the last block's feature maps is the same at every position: that
class's linear-layer weight divided by the map size. Grad-CAM at that layer
therefore reduces exactly to the class activation map
`relu(sum_k w[c, k] * A_k)`, which `export_onnx.py` builds into the exported
model. The export checks it against a gradient-based Grad-CAM (they agree to
within 2e-6 after normalisation).

## Datasets

- **DR classification:** [Kaggle Diabetic Retinopathy Dataset](https://www.kaggle.com/datasets/sachinkumar413/diabetic-retinopathy-dataset)
  by Sachin Kumar. 2,750 retinal fundus images across 5 severity classes.
- **Hard-exudate segmentation:** [IDRiD](https://idrid.grand-challenge.org/)
  ("A. Segmentation" subset) — 81 fundus images (54 train / 27 test) with
  pixel-level lesion annotations. This project uses the Hard Exudates
  annotations only.

## Project Structure

```
retina-ai-detection/
├── app.py                     Flask web server
├── train.py                   Classifier training pipeline (weighted loss)
├── predict.py                 Classifier inference + heatmap (ONNX Runtime)
├── evaluate.py                Classifier evaluation (referable-DR, kappa, etc.)
├── export_onnx.py             Exports and verifies the ONNX models the app serves
├── requirements.txt           Web app dependencies (no PyTorch)
├── requirements-dev.txt       Training, evaluation, export and test dependencies
├── tests/
│   └── test_smoke.py          End-to-end test of the web app
├── utils/
│   ├── class_info.py          Class names, labels, colours (no PyTorch import)
│   └── preprocess.py          Classifier image transforms (training/evaluation)
├── segmentation/
│   ├── seg_dataset.py         IDRiDExudateDataset
│   ├── seg_model.py           U-Net builder (segmentation_models_pytorch)
│   ├── seg_losses.py          Dice / BCE+Dice loss, dice & IoU metrics
│   ├── seg_train.py           Single-split trainer + shared training loop
│   ├── seg_train_kfold.py     5-fold cross-validation trainer
│   ├── seg_evaluate_test.py   Final held-out test evaluation
│   └── seg_predict.py         Web app inference (ONNX Runtime, feature flag)
├── templates/
│   └── index.html             Web interface (3-panel results: original / Grad-CAM / exudates)
├── public/static/             Stylesheet, sample images, result figures
│                              (served by Vercel's CDN, or by Flask locally)
├── vercel.json                Vercel function settings
├── Procfile, render.yaml      Render settings
└── model/
    ├── retina_model.pth              Baseline classifier
    ├── retina_model_weighted.pth     Class-weighted classifier (deployed)
    ├── exudate_unet_fold4.pth        Segmentation model (deployed)
    ├── classifier_cam.onnx           Served classifier, exported from the weighted model
    └── exudate_unet.onnx             Served segmentation model, exported from fold 4
```

## Deployment

**Vercel (recommended):** 1 vCPU and 2 GB of memory on the free plan, and
cold starts of a few seconds.

1. On [vercel.com](https://vercel.com), choose Add New, then Project, and
   import this GitHub repository. Vercel detects Flask from
   `requirements.txt` and uses `vercel.json`.
2. Deploy. No environment variables are needed; segmentation is on by
   default (`ENABLE_SEGMENTATION=false` turns it off).

Uploads are limited to 4.5 MB per request on Vercel's free plan, so the page
shrinks photos larger than 2048 pixels in the browser before sending them.

**Render:** 0.1 CPU and 512 MB on the free plan. The service sleeps after 15
minutes without traffic and takes about a minute to wake. Set the start
command to `gunicorn app:app --workers 1 --threads 1 --timeout 120`.

## License

MIT License. See LICENSE file for details.

## Author

Anurag Yadav — [github.com/Anurag-YadavIIH](https://github.com/Anurag-YadavIIH/retina-ai-detection)
