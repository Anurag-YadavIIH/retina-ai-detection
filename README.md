# Retinal Disease Detection AI

A web app and training pipeline that grades diabetic retinopathy from a retinal photo, shows where the model looked, and outlines hard exudates, with an evaluation built to hold up under scrutiny.

> **Not a medical device.** This is a portfolio and research project. It is not clinically validated and must not be used for diagnosis.

**At a glance**

- **What:** a Flask web app with two models: a 5-grade diabetic retinopathy (DR) classifier with a heatmap, and a hard-exudate segmentation model that outlines one type of lesion.
- **Problem:** DR is a leading cause of preventable blindness, and screening needs trained graders. Models that report a single "accuracy" number often fall apart when the test data is checked, so the focus here is evaluation that survives checking.
- **Result:** the latest classifier reaches a quadratic kappa of **0.887** (95% CI 0.85 to 0.92) on 392 held-out patients, against 0.805 for the previous model on the same patients, and catches **92%** of eyes that need referral at 90% specificity. The segmentation model reaches a Dice score of **0.678** on the 27 IDRiD test photos at full resolution, up from 0.616.
- **How:** every model version is tested on the same held-out patients, duplicate photos and contradictory labels are removed before splitting, each test set is used once, and results carry bootstrap confidence intervals.
- **Built with:** Python, PyTorch, torchvision, segmentation-models-pytorch, ONNX Runtime, Flask, OpenCV, Kaggle GPUs.

**Live demo:** [retina-ai-detection.vercel.app](https://retina-ai-detection.vercel.app). It runs on Vercel's free plan: the grade appears in about 2 to 3 seconds and the lesion outline at about 4, a few seconds more for the first request after a quiet spell. Try it with one of the sample photos in [public/static/sample_images/](public/static/sample_images/).

![Segmentation on IDRiD test photos: best, median and worst cases](docs/results/segmentation_1024_test_examples.png)

*Hard-exudate segmentation on three of the 27 IDRiD test photos (best, median and worst Dice). Left: photo. Middle: expert annotation. Right: model prediction in orange. The worst case (bottom) has only a few tiny, scattered exudates, the model's main weakness.*

## In plain words

Diabetes can damage the small blood vessels at the back of the eye. Doctors grade this damage on a five-step scale, from no disease to proliferative disease, where fragile new vessels grow and can bleed. Photos of the retina are graded to decide who needs to see an eye specialist. This project trains a model to suggest that grade and to highlight the regions it used. A second model marks hard exudates, small yellow fatty deposits that leak from damaged vessels. Most of the work went into making sure the reported numbers are honest: no photo, or copy of a photo, appears in both training and testing.

## What it does

- Upload a fundus photo (drag and drop). The browser shrinks very large photos before sending them.
- Get a suggested DR grade with a confidence score and the probability of each grade.
- Get screening advice: refer to an eye specialist or not. Referral is advised when the chance of Moderate-or-worse disease reaches 51.5%, the level that caught 92.1% of referable eyes and cleared 89.6% of the others on the 392 test patients (stored with the model in `model/classifier_card.json`).
- Pictures that do not look like a fundus photo (a landscape, a scanned page, an already filtered image) get no grade, because the model would grade them anyway. An "Analyse anyway" button is there for real photos the check gets wrong.
- Get a warning when the photo is very dark or blurred. The result is still shown, but on such photos the model can be confidently wrong.
- See a heatmap of the regions that drove the grade (Grad-CAM, computed in the same pass as the grade). Colour is faded out at the dark border and the edge of the picture; hotspots inside the eye are always shown.
- Click any result image to see it full size.
- See hard exudates outlined in orange, with the lesion area as a share of the eye. All three result images show the same crop of the eye, so they line up. The grade is shown first; the outline, from the slower segmentation model, follows a moment later.
- Nothing is stored: each photo is analysed from a temporary file that is deleted before the reply is sent.
- Three sample photos to try are in [public/static/sample_images/](public/static/sample_images/) (`idrid_55.jpg`, `idrid_65.jpg`, `idrid_75.jpg`, from the IDRiD test set).

## What I found

### Classifier: three versions, tested on the same patients

| Version | What changed | Training data |
|---|---|---|
| v1 | ResNet18, only the last layer trained, class-weighted loss | 2,750 filtered 256x256 images, 80/20 split |
| v2 | All layers trained; duplicates and contradictory labels removed; separate test set | 2,624 cleaned images, 70/15/15 split |
| v3.1 | Original photos instead of filtered copies, cropped to the eye, ResNet50 at 512x512 | 3,487 APTOS 2019 photos after de-duplication (2,711 for training) |

**On the 392 test patients that v2 and v3.1 share** (each model gets its own kind of input):

| Metric | v2 | **v3.1** |
|---|---|---|
| Quadratic-weighted kappa | 0.805 | **0.887** |
| Accuracy | 72.4% | **78.3%** |
| Macro F1 (average over the five grades) | 0.612 | **0.697** |
| Proliferative DR F1 | 0.507 | **0.708** |
| Severe DR F1 | 0.388 | **0.462** |
| Referable DR ROC-AUC | 0.953 | 0.951 |

**On the 70 test patients that v1 never trained on:** kappa 0.567 (v1), 0.826 (v2), 0.918 (v3.1). That subset is small, so it shows direction, not precision.

What this does and does not show:

- **Screening:** v3.1 flags 92.1% of referable eyes (Moderate or worse; 95% CI 88.2% to 95.8%) at 89.6% specificity. The threshold was set for 93% sensitivity on the validation set, to leave a margin, before the test set was scored.
- **The gain is in grading, not in screening.** Telling referable from non-referable eyes was already good (ROC-AUC about 0.95 for both). v3.1 is better at telling the disease grades apart, especially Proliferative DR.
- **Four changes are combined in v3.1:** unfiltered photos, higher resolution, a larger network and about 900 extra photos. I did not test them one at a time, so the gain belongs to the combination.
- **Severe DR is still the weakest grade.** 35% of Severe cases are graded Moderate. They are still referred, because Moderate counts as referable.

![v3.1 confusion matrix on the test set](docs/results/classifier_v3.1_confusion_matrix.png)

### Segmentation: higher resolution helped; extra data needs a better recipe

All scores are on the 27 IDRiD test photos, compared with the expert masks at the photos' full 4288x2848 resolution.

| Model | Mean Dice | Median Dice | Mean IoU |
|---|---|---|---|
| U-Net, 512x512 input (original) | 0.616 | 0.641 | 0.462 |
| **U-Net, 1024x1024 input** | **0.678** | **0.717** | **0.533** |
| U-Net, 1024, IDRiD plus DDR data | 0.683 | 0.735 | 0.534 |

- **1024 beats 512 on 23 of the 27 photos.** If the two were equally good, a split that lopsided would happen by chance about 3 times in 10,000 (sign test). At 512, a small exudate in a 4288-pixel-wide photo can shrink below one pixel.
- **Adding the DDR dataset did not earn its place.** It matched the IDRiD-only model on the IDRiD test, but scored lower on the IDRiD validation set (0.614 vs 0.667), and the rule was to choose on validation. It did generalise better to photos from another camera and clinic (Dice 0.518 vs 0.441 on DDR's own 171 test photos with exudates), which matters for an app that receives photos from anywhere.
- Earlier versions of this README reported 0.628 for the original model, scored on 512x512 masks. Scored at full resolution, the same model gets 0.616. The table above uses the full-resolution rule for every row.

## Why you can trust it

Each test set is held out from training and model selection, and is scored once. Every choice (best epoch, threshold, which model to keep) is made on a validation set. Before splitting, duplicate photos are found and photos with contradictory grades are dropped. The same test patients are used across classifier versions, matched by image fingerprint: 98.8% of matches agree on the grade, against 29% by chance. No test photo is closer than 0.989 similarity to any training photo, below the 0.995 level at which pairs are clearly the same photo. Results carry bootstrap 95% confidence intervals, all randomness is seeded, and every exported model is checked against PyTorch before it is saved. The full record, including mistakes and how they were caught, is in [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md), and the raw results are in [docs/results/](docs/results/).

## Worth a closer look

- **The dataset was a filtered copy of another dataset.** The Kaggle DR dataset turned out to be a 256x256, Ben Graham-filtered subset of the APTOS 2019 photos (exactly 370 Mild images in both, and all 2,750 images matched by fingerprint). So the earlier classifiers learned from filtered images while the app receives ordinary photos. v3.1 trains on the originals. [Matching examples](docs/results/classifier_v3.1_matching_examples.png).
- **A duplicate threshold that silently threw away a quarter of the data.** The first v3 run used a similarity threshold of 0.95 and merged about 1,000 photos, mostly different healthy eyes, as "duplicates". v3.1 measures the threshold from 101 known identical pairs (it came out at 0.995) and saves pictures of pairs at each similarity level so the choice can be checked by eye. [Duplicate pairs](docs/results/classifier_v3.1_duplicate_pairs.png).
- **Choosing by validation, even when the test set disagrees a little.** The DDR model was 0.005 Dice higher on the IDRiD test but lower on validation, so it was not adopted. Picking whichever model scores best on the test set would quietly turn the test set into a validation set.
- **A heatmap with no gradients.** ResNet ends in global average pooling and one linear layer, so Grad-CAM at the last block reduces exactly to a class activation map, `relu(sum_k w[c,k] * A_k)`. The exported model computes it in the same forward pass, checked against gradient-based Grad-CAM to within 2e-6. See [export_onnx.py](export_onnx.py).
- **Serving without PyTorch.** With PyTorch, the app needed over 1 GB and crashed a 512 MB free server on its first prediction. Served with ONNX Runtime, the earlier models peaked at about 425 MB on a full-size photo. The current, larger models peak at about 820 MB, which fits Vercel's 2 GB; the deployed function, models included, is about 350 MB, or about 275 MB with the 8-bit U-Net below.
- **8 bits where it is safe, full precision where it is not.** Storing the U-Net's numbers in 8 bits instead of 32 makes it 4 times smaller (98 to 25 MB) and about twice as fast on a CPU (2.05 to 1.12 s per photo, one thread). The photo itself is not changed. Quantizing every layer cost 0.011 Dice; keeping the first layer and the last three in full precision brings that down to 0.001 (0.677 vs 0.678 on the 27 test photos, worst single photo 0.024 lower), so that version is served. For the classifier, 8 bits changed the grade on 8 of 54 photos and the referral advice on 4 (21 of 54 grades when its first and last layers were kept in full precision), so the classifier stays in full precision. [quantize_unet.py](quantize_unet.py) refuses to write the file if mean Dice drops by more than 0.01 or any photo's by more than 0.05; [results](docs/results/segmentation_1024_int8_results.json).
- **Finding where six seconds went.** Each reply carries a `Server-Timing` header with the time of every stage. On Vercel it showed the U-Net taking 2.7 s and about 1.5 s spent just travelling between India and the US server. Moving the function to Mumbai saved about a second, and showing the grade before the lesion outline brought the first result down to 2 to 3 seconds. A second thread helped only 6%, because the free plan's 2 CPUs behave like about one core. See [utils/timing.py](utils/timing.py).
- **A bamboo forest graded "Proliferative DR, refer".** Classifiers give a grade for any picture, and the original quality check (is the picture reddish?) let a yellow-green forest path through. The app now checks two measured features before grading: the corners of a fundus photo are black (0 to 2.3 out of 255 on 82 real photos, 13 or more on 13 non-retina photos) and red clearly outweighs green inside the eye (1.65 to 3.15 against 0.82 to 1.84). No real photo is blocked, every non-retina photo fails at least one test, and the user can still choose "Analyse anyway". See [utils/quality.py](utils/quality.py).
- **Seeding matters.** Two "identical" unseeded segmentation runs gave validation Dice of 0.628 and 0.526. Everything is seeded now.

## Quick start

Tested on Python 3.12. This runs the web app with the models currently in `model/`.

```bash
git clone https://github.com/Anurag-YadavIIH/retina-ai-detection.git
cd retina-ai-detection
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt  # web app only: ONNX Runtime, no PyTorch
python app.py                    # then open http://localhost:5000
python -m pytest -q              # 15 end-to-end tests
```

**Retraining** is done in Kaggle notebooks on a free T4 GPU. Each notebook lists its inputs at the top, runs a preflight check before training, and exports an ONNX model for the app:

- [notebook/kaggle_train_classifier_aptos.ipynb](notebook/kaggle_train_classifier_aptos.ipynb): v3.1 classifier (APTOS 2019 competition data plus the Kaggle DR dataset).
- [notebook/kaggle_train_segmentation.ipynb](notebook/kaggle_train_segmentation.ipynb): 1024 segmentation model (IDRiD, uploaded as a private Kaggle dataset).
- [notebook/kaggle_train_classifier.ipynb](notebook/kaggle_train_classifier.ipynb) and [notebook/kaggle_train_segmentation_ddr.ipynb](notebook/kaggle_train_segmentation_ddr.ipynb): the v2 classifier and the DDR experiment.

The original local pipeline (`train.py`, `evaluate.py`, `segmentation/seg_train_kfold.py`) reproduces v1 and the 512 segmentation model; install `requirements-dev.txt` for it.

## Repository map

| Path | What it holds |
|---|---|
| `app.py`, `predict.py`, `segmentation/seg_predict.py` | Web app and model inference (ONNX Runtime) |
| `utils/fundus.py` | Photo preparation shared by the app and the export script (crop to the eye, resize) |
| `utils/quality.py` | The "is this a fundus photo?" check and the dark or blurred photo warnings |
| `utils/timing.py`, `utils/runtime.py` | Per-stage timing (Server-Timing header) and the ONNX Runtime thread count |
| `templates/`, `public/static/` | Web page, styles, sample images, older figures |
| `notebook/` | Kaggle training notebooks (current training pipeline) |
| `docs/PROJECT_HISTORY.md` | Timeline, decisions, every result and every mistake caught |
| `docs/results/` | Result files and figures from the latest runs |
| `model/` | `classifier_cam.onnx` and `exudate_unet_int8.onnx`, the models the app serves, and `exudate_unet.onnx`, the full-precision U-Net (checkpoints `.pth` are not in git) |
| `export_onnx.py` | Exports a PyTorch checkpoint to ONNX and checks it against PyTorch |
| `quantize_unet.py` | Makes the 8-bit U-Net and checks its Dice against full precision on the IDRiD test set |
| `train.py`, `evaluate.py`, `segmentation/` | Original local training and evaluation code (v1, 512 U-Net) |
| `tests/test_smoke.py` | End-to-end tests of the web app |
| `vercel.json`, `Procfile`, `render.yaml` | Hosting settings |

## Status and limitations

**Done:** both new models are trained, evaluated once on held-out data, exported to ONNX, checked against PyTorch, and served by the app. The app prepares photos exactly as in training (crop to the eye, resize to 512x512) and shows the heatmap in the eye's real proportions. The U-Net is served in 8 bits (Dice 0.677 vs 0.678), the classifier in full precision. The page sends the photo to `/predict` (grade, heatmap, referral advice) and `/segment` (lesion overlay) at the same time, so the grade appears before the slower segmentation finishes. Pictures that do not look like a fundus photo get no grade unless the user asks for one anyway. Fifteen end-to-end tests pass.

**Deployed** on Vercel (free plan, 2 GB, Mumbai region). The Render free tier (512 MB) is too small for the current models.

**Paused** at the end of November 2026. The open items, in order of value: test the classifier on another dataset (for example the IDRiD grading set), check the fundus-photo check on other cameras (APTOS, DDR, Messidor), and look into the heatmap's attention to the rim of the eye. They are tracked in [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).

**Known weaknesses:**
- APTOS photos come from one hospital network in India (Aravind Eye Hospital). Performance on other cameras and populations is unknown.
- The heatmaps sometimes light up the bright rim of the eye, which suggests the model partly relies on it, a possible shortcut worth investigating.
- Severe DR remains the weakest grade (F1 0.46), and the labels themselves are noisy: 21 groups of identical photos in the dataset carry different grades.
- The fundus-photo check was tuned on IDRiD photos and 13 non-retina pictures. Photos from other cameras may occasionally be flagged; "Analyse anyway" covers that.
- Segmentation covers hard exudates only, from 54 training photos. It misses photos with only a few tiny exudates (worst test photo: Dice 0.30).
- Not clinically validated, not a medical device.

## How this was built

I designed the experiments, ran the training on Kaggle and decided which models to keep and why. Every number in this README was checked against a saved result file in [docs/results/](docs/results/).

## Data, credits and licence

- **APTOS 2019 Blindness Detection** (Kaggle competition, photos from Aravind Eye Hospital), used under the competition rules. No APTOS images are included in this repository.
- **[Diabetic Retinopathy Dataset](https://www.kaggle.com/datasets/sachinkumar413/diabetic-retinopathy-dataset)** by Sachin Kumar (Kaggle): 2,750 images, a 256x256 filtered subset of APTOS 2019. The older sample images (`Healthy.png`, `Mild.png`, `Severe.png`) come from it; they are filtered images, so the app now flags them as not ordinary fundus photos.
- **IDRiD**: Porwal, P. et al. (2018). Indian Diabetic Retinopathy Image Dataset (IDRiD): a database for diabetic retinopathy screening research. *Data*, 3(3), 25. Licensed CC BY 4.0. Only the hard-exudate masks are used. The app's three sample photos are IDRiD test images, resized to 2048 pixels wide.
- **DDR**: Li, T. et al. (2019). Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening. *Information Sciences*, 501, 511 to 522. Licensed CC BY-NC-SA 4.0 by its authors; used for one experiment, not in the deployed models.

Code licence: MIT, see [LICENSE](LICENSE). The datasets keep their own terms.

## Contact

Anurag Yadav: [GitHub](https://github.com/Anurag-YadavIIH) · [LinkedIn](https://www.linkedin.com/in/anurag-yadav-ai)
