# Interview guide: Brain MRI Assistant

Senior-level questions about this project, with answers grounded in the code and the
measured results.

## Evaluation

**1. Your README used to say 90.4%. Is the model that good?**
No. When I rebuilt the exact held-out split I reproduced 90.4%, then hashed every image and
found 80% of the held-out images are pixel copies of training images. On the 40 held-out
images with no copy, accuracy is 55% with a 95% interval of 40% to 69%. I changed the README,
the model card and the health endpoint to say so (`eval/RESULTS.md`).

**2. How did you detect the leak?**
A 16x16 difference hash per image and the nearest training hash by Hamming distance
(`eval/leakage_check.py`). Matches at 0 bits had a median pixel difference of 0, so they are
real copies, not just similar slices. One near-copy (within 4 bits) even had a different label.

**3. Why is the clean set so small, and what does that do to your conclusions?**
Most of the test folder is duplicated. 40 images give a wide interval, and 33 of them are
glioma, so per-class numbers and macro F1 there mean little. I report the interval and say
which conclusions it supports: the model generalises much worse than 90%, and glioma recall
is the main weakness.

**4. Why report a confidence interval?**
With 40 images, 55% could be anywhere from about 40% to 69%. Without the interval a reader
would treat the point estimate as precise. I used the Wilson interval because it behaves well
at small n.

**5. What else was wrong with the training protocol?**
The best epoch was chosen on the same set used for the final number, which is optimistic, and
half the test folder was moved into training. `--dedup` now removes copied test images and
picks the epoch on a validation split carved from training.

**6. Why did you not retrain?**
The ImageNet weights could not be downloaded in the environment I had, and training from
scratch would not be comparable. The fixed pipeline is there and was smoke-tested end to end
with `--limit`; retraining is the first item in the model card.

**7. Which error matters most here?**
A glioma called "no tumor". It happened for 4 of 50 held-out gliomas, and three had 94% or
higher confidence, so the low-confidence warning does not help. That is why the app never
reassures and always lists a doctor to see.

**8. Is the model calibrated?**
On the leaked set ECE is 0.066, on the clean set 0.379. Confidence on new images is not
trustworthy. Temperature scaling on a validation split is the planned fix.

## System design

**9. Why ONNX Runtime instead of PyTorch at inference?**
The model is 8.6 MB and runs in about 7 ms on one CPU thread, which fits a serverless function
with no GPU and a small bundle. PyTorch would add hundreds of megabytes.

**10. How does the heatmap work, and what are its limits?**
It is a Class Activation Map: the classifier weights for the predicted class times the last
feature maps, upsampled and overlaid. It shows where the model looked, not where the tumor is,
and at 7x7 resolution it is coarse.

**11. Why put an LLM in a medical demo at all?**
To explain a fixed result in plain words. It never sees the image and never decides anything.
It gets a fact table per class, strict rules, and a filter replaces any reply that mentions a
medicine or dose. If it fails, a template report is used.

**12. How do you stop prompt injection through the chat?**
The browser sends the scan context back with each chat message, so it is untrusted. The server
validates it with Pydantic and rebuilds it: the finding must be one of the four known titles,
doctors and meanings come from the server's table, and unknown warnings or areas are dropped.
A test sends injection text in every field and checks none reaches the prompt.

**13. What protects the service from bad uploads?**
At most 3 files, never more than 6 MB read, format and pixel count checked from the header
before decoding (a decompression bomb is rejected without decoding), and a minimum size.

**14. How does the rate limit behave on Vercel?**
It is in memory, so each warm instance has its own window. It stops one client hammering one
instance, but it is not a quota. A real deployment would use the provider's firewall rules.

**15. What does CI check?**
Ruff, 27 tests that load the real ONNX model, a coverage gate at 85% (about 91% now), a
latency smoke run, pip-audit on pinned dependencies, and a full-history gitleaks scan.

## Judgment

**16. What would you need before anyone used this clinically?**
Patient-level splits, an independent external test set, calibration, subgroup analysis by
scanner and demographics, clinical validation, and regulatory approval as a medical device.
None of that exists, which is why it is labelled an educational demo.

**17. What did this project teach you?**
That the first thing to check in any benchmark is whether train and test overlap. One hash
per image turned a 90% claim into 55%, and saying so is worth more than the higher number.
