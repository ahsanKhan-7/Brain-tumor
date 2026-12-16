# Model card: Brain MRI Assistant classifier

| | |
|---|---|
| Architecture | MobileNetV2 (timm `mobilenetv2_100`), ImageNet weights, fine-tuned 7 epochs at 224x224 |
| Classes | glioma, meningioma, pituitary tumor, no tumor |
| Size and runtime | 8.6 MB ONNX, CPU, about 7 ms per image for the model alone on 4 vCPU Xeon (one thread) |
| Explanation | Class Activation Map from the last feature maps and classifier weights |
| Data | "Brain Tumor Classification (MRI)" by Sartaj Bhuvaji: Training 2870, Testing 394 images, single 2D slices, no patient ids |
| Training run shipped | `train.py --mix_test`: half of Testing moved into training, epoch chosen on the other half |

## Intended use

An educational demo of an image classifier with an explanation layer. It is **not a medical
device** and must not be used for diagnosis, triage or reassurance.

Out of scope: CT, X-ray, any scan that is not a single axial MRI slice, other conditions
(stroke, bleeding, infection, other tumors), children, and any clinical decision.

## Performance

Measured 2026-12-16 with `eval/evaluate.py`. Full detail in [`eval/RESULTS.md`](eval/RESULTS.md).

| Set | Images | Accuracy (95% CI) | Glioma recall |
|---|---:|---:|---:|
| Held-out half of Testing (the figure previously shown) | 198 | 90.4% (85.5 to 93.8) | 64% |
| Held-out images with no copy in training | 40 | **55.0% (39.8 to 69.3)** | 48% |

**Why the two numbers differ:** 80% of the held-out images are copies (median pixel
difference 0) of images the model trained on. The 90.4% mostly measures memory. The
40-image number is the honest one, but it is small and mostly glioma, so it is uncertain.
Even the dataset's own Training and Testing folders share 252 of 394 test images.

Also measured:

- Expected calibration error 0.066 on the 198-image set, 0.379 on the clean 40: the model is
  confident when it is wrong on new images.
- 4 of 50 held-out gliomas were called "no tumor"; three of those four had 94% or more
  confidence, so the low-confidence warning does not catch them.

## Fairness and subgroups

Not measurable: the dataset has no age, sex, scanner or site information.

## Safety design

- The LLM only rewrites the classifier's output in plain words, from a fixed fact table per
  class. Replies that mention a medicine, dose or prescription are replaced.
- Every result carries a "not a diagnosis" disclaimer and a list of which kind of doctor to see.
- Colour photos and low-confidence results (below 60%) get a warning and "uncertain" risk.

## How to improve it

1. Retrain with `--dedup` (drops test images copied from training, selects the epoch on a
   validation split) and report on the deduplicated test set.
2. Group slices by patient where a dataset provides ids, and split by patient.
3. Calibrate (temperature scaling on validation data) before showing a confidence number.
4. Evaluate on a second, independent dataset.
