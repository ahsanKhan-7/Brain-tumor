# Changelog

## [Unreleased]

### Found
- 80% of the held-out test images are copies of training images, so the reported 90.4%
  accuracy is inflated. On held-out images without a copy, accuracy is 55% (40 images).

### Added
- `eval/`: rebuilds the exact held-out split, checks for duplicates, and reports accuracy with
  confidence intervals, per-class precision and recall, confusion matrix, calibration error
  and latency.
- `model/evaluation.json`, served by `/api/health` in place of the single accuracy number.
- `train.py --dedup` (deduplicated test set, epoch chosen on validation data) and `--out`.
- 27 tests that run the real ONNX model, CI (ruff, pytest with coverage gate, pip-audit,
  gitleaks), Dependabot, latency benchmark, model card, security policy, interview guide.

### Changed
- Chat requests are validated and the scan context is rebuilt on the server.
- Uploads are checked for format and pixel count before decoding and never read past 6 MB.
- Per-client rate limit on POST routes; one retry on LLM timeouts, 429 and 5xx.
- Runtime dependencies pinned.
