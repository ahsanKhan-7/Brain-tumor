# Brain MRI Assistant

**Live demo:** https://brain-tumor-henna.vercel.app/

Upload a brain MRI image. The app tells which of 4 classes it looks like (glioma, meningioma, pituitary tumor, no tumor), shows a heatmap of the area the model focused on, and an LLM explains the result in simple words with the type of doctor to visit. The LLM is not allowed to mention any medicine.

## Architecture

```mermaid
sequenceDiagram
    participant U as Browser (public/index.html)
    participant A as FastAPI (api/index.py)
    participant M as MobileNetV2 (ONNX Runtime)
    participant L as LLM (Groq)
    U->>A: POST /api/analyze with MRI image
    A->>A: Preprocess to 224x224, check image quality
    A->>M: Run inference on CPU
    M-->>A: 4 class probabilities + feature maps
    A->>A: Build CAM heatmap
    A->>L: Result + grounded facts for that class
    L-->>A: Plain language report, no medicines
    A-->>U: Prediction, heatmap, report
    U->>A: POST /api/chat for follow-up questions
```

Classes: `glioma`, `meningioma`, `pituitary tumor`, `no tumor`. If the LLM call fails, a built-in fallback report is used.

## Folder layout
    api/index.py       FastAPI backend (ONNX inference, heatmap, LLM report)
    public/index.html  Web page (upload, results, heatmap, report)
    model/             model.onnx (8.6 MB), cam_weights.npy, classes.json
    train/train.py     Training + ONNX export script
    eval/              Held-out split, duplicate check, evaluation script, results
    tests/             API tests that run the real model
    bench/             Latency benchmark
    vercel.json  requirements.txt  .env.example

## Model
MobileNetV2 (ImageNet pretrained), fine-tuned at 224x224 on the Kaggle "Brain Tumor Classification (MRI)" dataset (Sartaj Bhuvaji, 3264 images).
The heatmap is a Class Activation Map (CAM), computed from the last feature maps and classifier weights.

### Measured results

The model's earlier 90.4% figure is inflated: 80% of the held-out test images are copies of
training images. On held-out images with no copy in training, accuracy is **55%** (95% CI 40%
to 69%, 40 images), and glioma recall is 48%.

| Evaluation set | Images | Accuracy (95% CI) | Glioma recall |
|---|---:|---:|---:|
| Held-out half of Testing (old headline) | 198 | 90.4% (85.5 to 93.8) | 64% |
| Held-out images with no copy in training | 40 | 55.0% (39.8 to 69.3) | 48% |

Speed on 4 vCPU Intel Xeon 2.10GHz, CPU only: about 7 ms for the model, and `POST /api/analyze`
with one 512x512 image at P50 21.4 ms, P95 29.1 ms, P99 31.3 ms (in-process, no LLM call).

How this was measured and what it means: [`eval/RESULTS.md`](eval/RESULTS.md) and
[`MODEL_CARD.md`](MODEL_CARD.md).

## Run locally
    pip install -r requirements-dev.txt uvicorn
    cp .env.example .env   # fill in GROQ_API_KEY; optional, without it a basic template report is shown
    uvicorn api.index:app --port 8000
Then open http://localhost:8000 in your browser (the same server serves the page and the API).

## Deploy on Vercel
1. Push this folder to a GitHub repo (or run `npx vercel` inside it).
2. Import the repo in Vercel. No build command needed.
3. Add environment variables: GROQ_API_KEY, and optionally LLM_MODEL (default openai/gpt-oss-120b).
4. Deploy, then open the URL and upload a scan.

## Test, evaluate, benchmark
    pytest -q --cov                                   # 27 tests, real ONNX model, no network
    python eval/evaluate.py --data path/to/dataset    # held-out metrics (see eval/RESULTS.md)
    python bench/run_bench.py                         # latency on your machine

## Retrain
    python train/train.py --data path/to/dataset --epochs 7 --dedup
Needs torch, torchvision, timm, onnx. Put ImageNet MobileNetV2 (timm) weights at train/mobilenetv2_100_pretrained.pth. The script exports to model/ (use `--out` to write elsewhere). `--dedup` drops test images copied from training and picks the epoch on a validation split; the shipped model was trained before this option existed.

## Security
Uploads are size, format and pixel checked before decoding, chat input is validated and the scan context is rebuilt on the server, and POST routes are rate limited. See [`SECURITY.md`](SECURITY.md).

## Limits
Educational demo, not a medical device. On new images it is right only about half the time. Trained on MRI only, so CT and X-ray images give meaningless results. It only knows 3 tumor types, not other brain diseases (stroke, bleeding, infection).

## More
[`MODEL_CARD.md`](MODEL_CARD.md), [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md), [`CHANGELOG.md`](CHANGELOG.md).
