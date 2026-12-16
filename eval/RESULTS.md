# Evaluation results

Measured on 2026-12-16 with the shipped `model/model.onnx` and the same preprocessing the API
uses. Dataset: "Brain Tumor Classification (MRI)" by Sartaj Bhuvaji (Training 2870 images,
Testing 394). Hardware: 4 vCPU Intel Xeon @ 2.10GHz, onnxruntime CPU, one thread.

## Headline

The model's reported 90.4% accuracy is inflated by duplicate images. On held-out images that
have no copy in the training data, accuracy is **55% (95% CI 40% to 69%, 40 images)** and the
model finds fewer than half of the gliomas.

## Numbers

| Evaluation set | Images | Accuracy (95% CI) | Glioma recall | ECE |
|---|---:|---:|---:|---:|
| Whole Testing folder (half was used in training, not a fair test) | 394 | 0.947 (0.920 to 0.965) | 0.800 | 0.041 |
| Held-out half of Testing, the README's 90.4% | 198 | 0.904 (0.855 to 0.938) | 0.640 | 0.066 |
| **Held-out images with no near-duplicate in training** | **40** | **0.550 (0.398 to 0.693)** | **0.485** | **0.379** |

Held-out half, per class (rows are the true class, columns the prediction):

| | glioma | meningioma | no tumor | pituitary | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| glioma | 32 | 14 | 4 | 0 | 1.000 | 0.640 |
| meningioma | 0 | 58 | 0 | 0 | 0.795 | 1.000 |
| no tumor | 0 | 0 | 53 | 0 | 0.930 | 1.000 |
| pituitary | 0 | 1 | 0 | 36 | 1.000 | 0.973 |

## How the leak was found

`eval/make_split.py` rebuilds the exact held-out half from training (torch seed 0) and
reproduces 0.904 and every per-class recall in the README, so the numbers above are for the
same split. `eval/leakage_check.py` then hashes every image (16x16 difference hash) and finds:

- 158 of 198 held-out images (80%) are within 4 bits of 256 of a training image; 155 are an
  exact hash match. Matched pairs have a median pixel difference of 0, so they are copies.
- Even without `--mix_test`, 252 of the 394 Testing images have a copy in the Training folder,
  so the "strict" 79.9% is inflated too.
- The 40 clean images are 33 glioma, 2 meningioma, 5 pituitary and no "no tumor" images,
  so per-class numbers on that set are very rough and macro F1 is not meaningful.

## What it means

- The most serious error is a glioma read as "no tumor": 4 of 50 held-out gliomas, 4 of 33
  clean ones (the same four images). Three of the four had 94% to 98% confidence, so the
  low-confidence warning (below 60%) caught only one. The UI and report already say it is not a diagnosis; this result is why.
- Calibration on clean images is poor (ECE 0.379): the model is confident when it is wrong.

## What would fix it

Deduplicate across splits before training (`train/train.py --dedup`, added in this change),
pick the best epoch on a validation split instead of the test set, and retrain. That needs the
ImageNet pretrained weights, which this environment could not download, so the shipped model
is unchanged and these numbers describe it as it is.

## Reproduce

```bash
git clone https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet data
pip install -r requirements.txt torch        # torch only for make_split.py
python eval/make_split.py --data data        # rewrites eval/heldout_split.json (198 files)
python eval/leakage_check.py --data data     # rewrites eval/clean_heldout_split.json (40 files)
python eval/evaluate.py --data data --split heldout
python eval/evaluate.py --data data --split clean
```
