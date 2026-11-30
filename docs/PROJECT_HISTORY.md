# Project history

A running record of what was built, why, and what the numbers are. Chat and
Claude Code transcripts get deleted over time; this file lives in git, so it
does not. Add a dated entry to the **Session log** at the end of every work
session (see "How to keep this file useful" at the bottom).

## Timeline (from git history)

| Date | What happened |
|---|---|
| 2026-05-20/21 | ResNet18 classifier, training pipeline, Flask app, Grad-CAM, README, first Render deploy (Python 3.11), sample images. |
| 2026-07-15 | Accuracy-only results replaced with screening and grading metrics (sensitivity, specificity, ROC-AUC, PR-AUC, quadratic-weighted kappa). Class-weighted loss: Severe F1 0.00 to 0.24, screening sensitivity held at 90%. Shared class metadata (labels, descriptions, colours). |
| 2026-07-23 | IDRiD hard-exudate segmentation: data pipeline, U-Net with ResNet34 encoder, Dice losses, 5-fold CV, held-out test, checkpoint (test Dice 0.628), overlay in the web app behind `ENABLE_SEGMENTATION`. Grad-CAM `.cpu()` fix. |
| 2026-09-01 | Weighted classifier deployed; README documents both capabilities. |
| 2026-11-22 | Live demo fixed and serving rebuilt for Vercel; data-quality audit; Kaggle segmentation retraining notebook. Details below. |

## Key numbers

- **Classifier** (weighted ResNet18, Kaggle DR dataset, 2,750 images): Severe F1 0.000 to 0.240 with class weighting; kappa 0.653 (0.673 once leaked duplicates are removed from validation); referable-DR screening sensitivity about 90%.
- **Segmentation** (U-Net ResNet34, IDRiD, fold 4): 5-fold CV Dice 0.560 +/- 0.059; test Dice 0.628 (median 0.653), IoU 0.475, computed on 512x512 masks.

- **Retrained classifier (Kaggle, 2026-11-27, not yet deployed):** full fine-tuning on de-duplicated data, held-out test of 394 images: quadratic kappa 0.803 (95% CI 0.754 to 0.849), accuracy 72.1%, macro F1 0.607, referable sensitivity 86.5% (CI 81.6 to 91.1) at specificity 90.0%, referable ROC-AUC 0.953. Per-grade F1: No_DR 0.98, Moderate 0.65, Mild 0.53, Proliferate 0.49, Severe 0.38. On the 70 test images neither model trained on: kappa 0.567 to 0.826, accuracy 58.6% to 75.7%, macro F1 0.448 to 0.679.
- **Retrained segmentation (Kaggle, 1024, 2026-11-27, not yet deployed):** 27 IDRiD test photos scored at full resolution: Dice 0.678 (median 0.717), IoU 0.533, versus 0.616 / 0.462 for the old model under the same rule; better on 23 of 27 photos (sign test p about 0.0003). Flip averaging adds only 0.004.
- **v3.1 classifier (APTOS originals, ResNet50 at 512, 2026-11-28) - current best:** matching recipe measured on real data (ben32 on the uncropped photo: 98.8% of best matches share the grade, chance 29%); all 2,750 matched; duplicate threshold 0.995 from 101 known identical pairs (3,487 of 3,662 photos kept, 79 in contradictory groups dropped); no test photo closer than 0.989 to any training photo. Test = the same 392 patients as v2's test: kappa 0.887 (95% CI 0.848 to 0.918), accuracy 78.3%, macro F1 0.697, referable sensitivity 92.1% (CI 88.2 to 95.8) at specificity 89.6% (threshold set for 93% on validation), referable ROC-AUC 0.951. F1: No_DR 0.99, Mild 0.61, Moderate 0.71, Proliferate 0.71, Severe 0.46. Same patients, v2 (256 filtered): kappa 0.805, accuracy 72.4%, macro F1 0.612, Proliferate F1 0.51, Severe 0.39, referable ROC-AUC 0.953 (so the gain is in grading, not in referable vs non-referable separation). 70 patients unseen by v1: kappa v1 0.567, v2 0.826, v3.1 0.918. The gain combines four changes (unfiltered photos, 512 resolution, ResNet50, about 900 extra APTOS photos the 256x256 set left out) and is not separated by an ablation.
- (superseded) **v3 classifier (APTOS originals, ResNet50 at 512, 2026-11-28):** test 398 photos (fresh split, NOT the same patients as v2): kappa 0.878 (CI 0.844 to 0.908), accuracy 77.6%, macro F1 0.668, referable sensitivity 89.8% (CI 85.6 to 93.8) at specificity 90.5% (threshold set for 93% on validation), ROC-AUC 0.956. F1: No_DR 0.98, Moderate 0.74, Mild 0.55, Proliferate 0.63, Severe 0.44. Caveats: matching to the 256x256 set failed (0.5% matched), so no same-patient comparison; the 32x32 fingerprint de-duplication was too loose (only 2,649 of 3,662 photos kept; test had 154 No_DR where about 270 were expected), so the split needs redoing before these numbers are quoted.
- **v3 segmentation (IDRiD + DDR, 1024, 2026-11-28):** IDRiD test Dice 0.683 (median 0.735) vs 0.678 for IDRiD-only 1024 (better on only 9 of 27 photos: no real difference) and 0.616 for the original. Best epoch 4, IDRiD validation Dice 0.614 vs 0.667 for IDRiD-only, so by the validation rule IDRiD-only stays. DDR test (171 photos with exudates): 0.518 vs 0.441 (IDRiD-only) vs 0.407 (original): adding DDR generalises better to another camera and clinic. The 'false alarm photos' count (any predicted pixel) is too strict to be useful.

## Decisions and why

- **Metrics over accuracy.** An internship rejection followed an "88% accuracy" claim. Screening needs sensitivity, specificity, ROC-AUC and kappa, and the project reports those.
- **Class-weighted loss.** Severe DR was never predicted (F1 0.000). Weighting fixed that at negligible cost to screening sensitivity.
- **Seeding is mandatory.** Two unseeded runs of the same setup gave Dice 0.628 and 0.526.
- **IDRiD masks.** Palette TIFFs with raw values {0,1}; never `.convert("L")` them (the red entry becomes 76). `IDRiD_81_EX.tif` is RGBA.
- **512 training resolution** came from a 4 GB GTX 1050. Kaggle's 16 GB GPUs remove that limit.
- **ONNX Runtime for serving.** Render's free tier has 512 MB of RAM; PyTorch alone used most of it.
- **Vercel over Render.** 2 GB of memory on the free plan. Hugging Face free CPU Spaces stopped allowing Docker/Gradio apps in mid 2026.
- **Nothing stored on the server.** Uploads go to a temp file and are deleted; images return as data URLs. Required by Vercel, and patient photos are never kept.

## 2026-11-22 in detail

### Why the live demo failed
Render free tier: 512 MB RAM, 0.1 CPU. PyTorch plus a full-resolution overlay ran out of memory on the first prediction (502 after about 30 s, then the instance restarted).

### What changed
- Server uses ONNX Runtime; PyTorch and OpenCV removed. `requirements.txt`: Flask 3.0.0, gunicorn 21.2.0, numpy 1.26.2, onnxruntime 1.22.1, Pillow 10.1.0. Training tools moved to `requirements-dev.txt`.
- `export_onnx.py` builds `model/classifier_cam.onnx` (logits and CAM from one forward pass; for a GAP+FC ResNet18, Grad-CAM at layer4 equals CAM, checked within 2e-6) and `model/exudate_unet.onnx`. Each export is compared with PyTorch before it is written. It reads the U-Net input size from the checkpoint and takes an optional checkpoint path.
- Heatmap drawn on the 224x224 centre crop the model sees (it was stretched over the whole photo, which shifted hotspots).
- Lesion overlay capped at 1024 px. Peak memory on a 4288x2848 photo: about 370 to 420 MB (was about 1.2 GB).
- Browser shrinks uploads to 2048 px before sending (a 7 MB photo becomes about 0.5 MB). The models work at 256 and 512 px anyway.
- Static files moved to `public/static/`; `vercel.json` added; Python 3.12.
- `tests/test_smoke.py`: 5 end-to-end tests.
- `segmentation/seg_predict.py` reads the input size from the ONNX file, so a retrained 1024 model drops in with no code change.

### Data-quality audit (Kaggle DR dataset)
- 101 groups of pixel-identical duplicates; 25 validation images (seed-42 split) had an identical twin in training.
- 21 duplicate groups (43 images) carry conflicting grades, e.g. the same image labelled Moderate and Proliferate.
- Leak-free re-score: kappa 0.653 to 0.673, accuracy 63.3% to 64.6%, Severe F1 0.240 to 0.247.

### Kaggle retraining notebook
`notebook/kaggle_train_segmentation.ipynb`: 1024 training resolution, 512 crops with 70% centred near a lesion, flips, 90-degree rotations, mild brightness/contrast, BCE + Dice, mixed precision, AdamW with cosine schedule, full seeding, 44/10 train/validation split, best epoch by validation Dice, early stopping. Scores old and new models once on the 27 IDRiD test photos at full original resolution, plus flip averaging, and exports `exudate_unet.onnx` with a parity check.
- Run on **GPU T4 x2** with Internet on.
- The old 0.628 was computed on 512 masks; at full resolution it will score lower. Compare with the notebook's own table.
- A 1024 U-Net peaks at about 633 MB and 2.3 s per photo: fine on Vercel, too big for Render's 512 MB.

## Open items

- [x] Commit and push the 2026-11-22 changes (64a8cf6).
- [ ] Import the repo into Vercel; update the README's Live Demo link.
- [ ] Run the Kaggle notebook; update README numbers from `seg_results_1024.json`.
- [x] Run `notebook/kaggle_train_classifier.ipynb` and `kaggle_train_segmentation.ipynb` on Kaggle (results under Key numbers).
- [x] Run the v3 notebooks (results under Key numbers).
- [x] Run v3.1 of `kaggle_train_classifier_aptos.ipynb` (results under Key numbers): tries several matching recipes (ben32 / band64 / BGR / mirror, three crops) and uses the one whose best matches agree on the grade most often; duplicate threshold measured from the 256x256 set's identical pairs (fallback 0.99, was 0.95); exact-pixel duplicates always merged; leak check and diagnostic pictures saved.
- [x] App switched to v3.1 classifier + 1024 U-Net (2026-11-28): shared `utils/fundus.py` (crop to eye, resize to the ONNX input size; 224 path kept for old models), `export_onnx.py` reads arch/size from checkpoints (re-export identical to Kaggle's file), heatmap shown in the eye's real proportions, IDRiD sample photos added, 7 tests pass, peak 820 MB and about 2.5 s per photo on 1 thread, function about 350 MB.
- [x] App improvements (2026-11-28): referral advice from the validated threshold (0.5147: 92.1% sensitivity, 89.6% specificity on 392 test patients; `model/classifier_card.json`); photo-quality warnings (`utils/quality.py`; thresholds set on 81 real IDRiD photos, none of which trigger, and degraded copies, all of which do); square panels with click-to-enlarge; heatmap faded at the dark border and picture edge (7%), hotspots inside the eye kept. 9 tests pass. Found: on a dark, blurred photo the model still says Proliferative 84.5%, so the warnings matter; heatmaps sometimes highlight the eye's rim (possible shortcut).
- [x] All three result panels cropped to the same eye region (`fundus_box`); lesion area now reported as a share of the eye, not of the whole picture. Checked: no OpenAI or other API use, no keys in the code, notebooks or git history; `.env` and `kaggle.json` ignored.
- [x] Deployed on Vercel (2026-11-28, commit c01c898): https://retina-ai-detection.vercel.app. Live check from a browser: all three samples give the same grades and referral advice as locally, all panels returned; about 9 s for the first request and 6 to 7 s after (one shared CPU on the free plan, against 2.5 s locally).
- [x] 8-bit models (2026-11-28): U-Net served in 8 bits (`quantize_unet.py`, `model/exudate_unet_int8.onnx`; Dice 0.6773 vs 0.6781, worst photo -0.024, 98 to 25 MB, 2.05 to 1.12 s per photo; whole request about 1.9 s vs 3.0 s locally, peak memory 646 vs 769 MB on the samples; Vercel bundle 73 MB smaller). Classifier stays full precision (8-bit: same grade on 46 of 54 photos, referral changed on 4). Results in `docs/results/segmentation_1024_int8_results.json`. 10 tests pass.
- [x] Live speed after the 8-bit deploy (c6c0944, measured from India 2026-11-29): 5.9 to 6.7 s per sample photo once warm (was 6 to 7 s), 8.7 s for the first. Live lesion areas match the 8-bit model (idrid_55: 5.54%). The function runs in iad1 (US East); about 0.3 s is network, about 5 s is compute on Vercel's CPU against 1.9 s locally, so the 2x U-Net gain mostly does not show up live.
- [x] Server-Timing header on every prediction (`utils/timing.py`, 5797bdf). Live on Vercel (iad1, 1 thread, warm): U-Net 2.7 to 2.9 s, classifier 0.6 s, heatmap 0.2 s, everything else about 0.4 s; app total 3.8 to 4.5 s, against 5.6 to 6.9 s seen by the browser in India. A 0.35 MB upload that the app rejects at once still took 1.4 to 1.7 s, so about 1.5 s is the trip to US East, not compute. The function has 2 CPUs (cgroup quota) but used 1 thread.
- [x] Threads and region: ONNX Runtime now uses one thread per CPU, at most 4 (`utils/runtime.py`; ORT_THREADS still overrides). On a 2-CPU test machine: whole prediction 2.07 to 1.21 s, identical outputs, same peak memory (655 MB). Function region moved to Mumbai (`"regions": ["bom1"]` in vercel.json; Hobby allows one region).
- [x] Live after 966011c (bom1, 2 threads, measured from India): 4.0 to 4.3 s per photo once warm (was 5.6 to 6.9 s), 5.0 s for the first. The rejected 0.35 MB upload now takes about 0.44 s (was 1.4 to 1.7 s): the region move saved about 1 s. Two threads barely helped on Vercel (U-Net 2.65 to 2.48 s, classifier 0.60 to 0.54 s), so the 2 CPUs the container reports are not 2 full cores. Grades, referral advice and lesion areas unchanged. The U-Net (about 2.5 s) is now most of the wait.
- [x] Grade first, overlay second (2026-11-30): new `/segment` endpoint; `/predict` skips segmentation when sent `segmentation=separate` (without it, both still come back together); the page calls both at once, shows the grade as soon as it arrives with a placeholder in the lesion panel (shaped like the eye crop, so nothing jumps), and ignores a late overlay if the user has started over. Locally: grade at 1.4 s, overlay at 1.7 s, no console errors. 13 tests pass. Live after 2e77b5e (bom1, measured from India, 4 runs): grade shown at 2.0 to 3.3 s, overlay at 3.7 to 4.5 s (before: everything at 4.0 to 4.3 s). The grade takes longer than its 1 s of work alone because both requests land on the same Vercel instance and share its CPU while the U-Net runs (server time for /predict 1.5 to 2.8 s). Starting /segment only after the grade arrives would show the grade at about 1.5 s but the overlay at about 5 s.
- [x] Not-a-fundus gate (2026-11-30): a bamboo forest photo came back "Proliferative DR 32.7%, refer" with no warning, because the old check (redness = (R-B)/(R+G+B) >= 0.12) passed its yellow-orange path (0.23). New `fundus_problem()` in `utils/quality.py`: median corner brightness <= 30 (82 fundus photos 0 to 2.3; 13 non-retina photos 13 to 255) and red/green inside the eye >= 1.3 (fundus 1.65 to 3.15; non-retina 0.82 to 1.84), plus the old redness and eye-area tests. Results: 0 of 85 fundus photos blocked (81 IDRiD, 3 samples, scikit-image's retina), dark and blurred copies pass, greyscale copies blocked, 13 of 13 non-retina photos blocked (scikit-image samples plus the bamboo photo), all Ben Graham-filtered Kaggle images blocked. `/predict` and `/segment` answer 422 with `not_fundus: true` unless sent `force=1`; the page shows the reason with "Choose Another Photo" and "Analyse Anyway" (forced results carry the warning). 15 tests pass. Not yet checked on other cameras (APTOS, DDR, Messidor); the override covers a wrongly blocked photo.
- [ ] Possible next: external validation of the classifier (e.g. IDRiD grading set).

## Session log

Newest first. One entry per work session: date, what changed, results, decisions, what is next.

### 2026-11-29 and 2026-11-30 (project paused after this)
- Speed: 8-bit U-Net live (c6c0944); Server-Timing header (5797bdf) showed the U-Net at 2.7 s on Vercel and about 1.5 s of travel to US East; one thread per CPU and Mumbai region (966011c); grade and lesion outline as two parallel requests (2e77b5e). Live: grade at 2 to 3 s, outline at about 4 s (was 6 to 7 s for everything).
- A bamboo forest photo was graded "Proliferative DR, refer": added the not-a-fundus gate with an "Analyse anyway" option (a1895aa). Details under Open items.
- README brought up to date and the project paused. To resume: read this file and the open items; the models, notebooks and results are all in the repo, and the checkpoints (.pth) are in model/ locally, not in git.

### 2026-11-28
- Moved training to v3.1 classifier (APTOS originals, ResNet50 at 512) and the 1024 U-Net; both served on Vercel (c01c898, live link 808a36f). Referral advice, photo-quality warnings, eye-cropped panels, README rewritten from `docs/results/`. Details under Key numbers and Open items.
- 8-bit quantization (ONNX Runtime static QDQ, per-channel, U8 activations, S8 weights, MinMax, calibration on IDRiD training photos only). U-Net, all layers: Dice 0.6673 (-0.011, worst photo -0.108). U-Net with `/encoder/conv1/Conv` and the last three convs (decoder block 4 and segmentation head) kept in full precision: 0.6773 (-0.0008, worst -0.024), adopted. Classifier: 8-bit changed the grade on 8 of 54 photos and the referral on 4 (median probability change 14 points); keeping conv1 and fc in full precision was worse (21 of 54 changed). Classifier kept in full precision; it takes only about 0.3 s anyway.
- Calibration note: with 14 photos, `CalibMaxIntermediateOutputs` must not divide 14 evenly in ORT 1.22 ("No data is collected"); 3 works. Percentile calibration ran out of memory.

### 2026-11-27
- Found that the current classifier trained only its final layer (all convolutional layers frozen, 10 epochs): the main reason for kappa around 0.65.
- Wrote `notebook/kaggle_train_classifier.ipynb`: drops the 43 images in contradictory duplicate groups and 83 extra copies (2,624 clean images), stratified 70/15/15 split (1,836 / 394 / 394), fine-tunes all ResNet18 layers (backbone lr 1e-4, head 1e-3, AdamW, cosine, class weights, label smoothing 0.05), picks the epoch by validation kappa and the referable threshold by validation sensitivity 90%, tests once with bootstrap 95% CIs, exports `classifier_cam.onnx` with logit and Grad-CAM parity checks.
- Verified on the real dataset: duplicate counts match the 2026-11-22 audit exactly; the rebuilt seed-42 split matches the old validation set exactly. Only 70 of the 394 test images were unseen by the old model, so the before/after table uses those 70 and is indicative only.
- The notebook reads the public Kaggle dataset (sachinkumar413/diabetic-retinopathy-dataset) directly; the repo copy is the same files with folders renamed. The old split is checked against a fingerprint of the old training images before the comparison runs (verified with Kaggle folder names).
- Pushed 64a8cf6 (the 2026-11-22 work) with no AI co-author line.
- Found that the Kaggle DR dataset is a 256x256, Ben Graham-filtered copy of the APTOS 2019 training photos (class counts match, e.g. exactly 370 Mild). The deployed classifier was therefore trained on filtered images while the app sends ordinary photos: a domain mismatch for real uploads.
- Wrote `notebook/kaggle_train_classifier_aptos.ipynb` (v3): original APTOS photos cropped to the eye (same `crop_to_fundus` as the app will use), ResNet50 at 512, every 256x256 image matched to its APTOS original by fingerprint (gated: at least 95% matched and 97% grade agreement, else a fresh split) so the same 394 test patients are kept, near-duplicate removal on the originals, referable threshold set for 93% sensitivity on validation, comparison with v1 and v2 on the same patients. Server cost measured: 0.31 s and 284 MB per photo.
- Wrote `notebook/kaggle_train_segmentation_ddr.ipynb` (v3): adds DDR (Hugging Face ctmedtech/DDR-dataset, public; ~530 training photos with hard-exudate masks; test masks are in a folder misspelled `tet`), half of each batch from IDRiD, model chosen on the same 10 IDRiD validation photos, tested on the same 27 IDRiD photos plus DDR's 225 test photos.
- Both smoke-tested end to end (matching on simulated APTOS built from real IDRiD photos with a deliberately different pipeline: 70 of 70 matched, similarity 0.999).
- Ran both notebooks on Kaggle (T4). Results recorded under Key numbers. Caveat: referable sensitivity on test (86.5%) came in below the 90% target set on validation; the 90% is inside the confidence interval but not met. Worst segmentation cases are photos with only a few tiny, scattered exudates (IDRiD_80, Dice 0.30 for both models).
- Pre-training review of both Kaggle notebooks. Fixed: classifier notebook never installed onnx/onnxruntime (export would have failed after training); plots hidden by matplotlib Agg backend; RGBA mask rule now matches seg_dataset.py (any colour channel); IDRiD files found by name instead of folder; fullest dataset folder chosen if several; undefined kappa guarded. Added a preflight cell to both (ONNX export of the untrained model, mask checks, old model loading) so failures happen in minutes. Recommend Save Version (Commit) on Kaggle so runs survive a closed browser.
- Verified on real IDRiD (54 train / 27 test, all masks match photos, IDRiD_81 RGBA is pure black/red) with smp 0.5.0: full notebook runs; old fold4 model scores 0.6273 on 512 masks with the notebook's scoring (README 0.6276) and 0.616 Dice / 0.462 IoU at full resolution, which is the baseline the 1024 model must beat.
- Found that older Claude Code transcripts for this repo had been deleted by the default 30-day cleanup.
- Wrote this file and `CLAUDE.md` so the history lives in git.

### 2026-11-22
- Diagnosed the broken Render demo (out of memory), moved serving to ONNX Runtime, prepared Vercel deployment, audited duplicates, wrote the Kaggle segmentation notebook. See "2026-11-22 in detail".

## How to keep this file useful

At the end of every session, add an entry to the Session log and tick or add Open items. In Claude Code, just say "update the project history". `CLAUDE.md` tells Claude to read this file at the start and update it at the end.
