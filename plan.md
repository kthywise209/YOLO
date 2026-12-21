# YOLO Learning Lab: Project Plan

## 1. Goal

Build a local web app that teaches how YOLO works by letting me experiment with it. Each page covers one idea: read a short explanation, change something, see the result.

By the end I should be able to:

- Explain boxes, classes, confidence, IoU and NMS, and predict what changing a threshold will do
- Choose a model size by trading speed against accuracy
- Read precision, recall, mAP and a confusion matrix
- Label a small dataset, train YOLO on it, and diagnose what went wrong

**Not in scope for now:** cloud deployment, user accounts, a mobile app, writing YOLO from scratch.

## 2. Key decisions

| Area | Choice | Why |
|---|---|---|
| Model | Ultralytics YOLO26, starting with `yolo26n.pt` | Current Ultralytics family; one API covers detection, segmentation, pose and training |
| UI | Streamlit, multipage | Python only; sliders and images take a few lines |
| Live webcam | `streamlit-webrtc` | Smooth video inside the page |
| GPU | PyTorch with CUDA 13.2 | Uses the RTX 4060 Laptop GPU (8 GB); falls back to CPU |
| Python | 3.14 (already installed) | Windows wheels exist for the packages checked, including CUDA PyTorch |
| Tests | `pytest` | Mainly for the IoU, NMS and metric code I write myself |

**If something fails to install or run on 3.14:** switch the environment to Python 3.13 instead of debugging it.

**License:** Ultralytics code and models are AGPL-3.0, and by default so are models trained with them. That suits personal learning. Closed-source or private internal business use needs their Enterprise License.

## 3. App pages

| # | Page | What I do | What I learn |
|---|---|---|---|
| 1 | **Detect** | Upload an image or pick a sample; move the confidence slider; filter classes | What a detection is: box, class, confidence |
| 2 | **IoU and NMS** | Move two boxes and watch IoU change; step through NMS one box at a time | How overlap is measured and duplicates are removed |
| 3 | **Compare models** | Run n / s / m on the same image, side by side | Speed versus accuracy, and the effect of image size |
| 4 | **Live** | Run detection on the webcam or a video file, with an FPS counter | Real-time limits and where the time goes |
| 5 | **Tasks** | Switch between detection, segmentation and pose | What else YOLO can output |
| 6 | **Dataset** | Browse images with their labels, class counts and box sizes | YOLO label format; spotting bad data |
| 7 | **Train** | Set epochs, image size and batch; start a run; watch the loss curves | Transfer learning, overfitting, augmentation |
| 8 | **Evaluate** | View metrics and the confusion matrix; browse the worst mistakes | Precision, recall, mAP, and how models fail |

Every page has the same three parts:

1. **Concept:** a short plain-language explanation
2. **Experiment:** the controls and the result
3. **Check yourself:** 2 or 3 questions with hidden answers, e.g. "What happens to recall if you raise confidence to 0.9?"

## 4. Structure

```text
YOLO/
├── app.py                 # Home page and navigation
├── pages/                 # One file per page; UI only
├── core/                  # No Streamlit imports, so it can be tested
│   ├── detector.py        # Load models, run predictions
│   ├── boxes.py           # My own IoU and NMS
│   ├── datasets.py        # Read and check YOLO labels
│   ├── training.py        # Start training, read progress
│   └── metrics.py         # My own precision and recall
├── content/               # Explanations and quiz questions (Markdown)
├── samples/               # A few small test images
├── tests/
├── requirements.txt
├── README.md
└── plan.md
```

**Large files live outside this folder.** The repo is inside OneDrive, which would try to sync the thousands of files in a virtual environment or dataset. Use:

- `C:\dev\yolo-lab\.venv` for the Python environment
- `C:\dev\yolo-lab\data` for datasets, model weights and training runs, with the path set through `YOLO_LAB_DATA` in `.env`

## 5. Milestones

Each milestone leaves a working app. Finish its "done when" check before moving on.

### M0: Setup
- [ ] Create the environment and install packages
- [ ] Add `*.pt`, `*.onnx`, `runs/` and `datasets/` to `.gitignore`
- [ ] Add setup and run steps to `README.md`
- **Done when:** `torch.cuda.is_available()` prints `True` and YOLO detects objects in one sample image

### M1: First detection (page 1)
- [ ] `core/detector.py`, with the loaded model cached between interactions
- [ ] Detect page with upload, samples, confidence slider, class filter and results table
- **Done when:** I can upload a photo and see boxes change as I move the slider

### M2: How it works (pages 2 and 3)
- [ ] Write IoU and NMS by hand, with tests
- [ ] IoU and NMS page with the step-through view
- [ ] Compare page with timings, ignoring the slower first run
- **Done when:** my IoU and NMS match `torchvision.ops` in the tests

### M3: Video and other tasks (pages 4 and 5)
- [ ] Webcam and video file detection
- [ ] Segmentation and pose
- **Done when:** the webcam runs at 15 FPS or better with `yolo26n`

### M4: Train my own model (pages 6 and 7)
- [ ] Do a practice run on the tiny `coco8` dataset to prove the pipeline works
- [ ] Collect and label 100 to 200 images of 2 or 3 everyday objects, using Label Studio or CVAT
- [ ] Split into train, validation and test sets, keeping near-identical photos in the same set
- [ ] Dataset page that flags missing labels, invalid boxes and class imbalance
- [ ] Train page that runs training as a separate process, so the UI stays responsive
- **Done when:** a model trained on my objects finds them in the Detect page

### M5: Evaluate and improve (page 8)
- [ ] Metrics, confusion matrix and a gallery of the worst mistakes
- [ ] Change one thing (more data, image size or augmentation), retrain and compare
- **Done when:** I can explain in writing why the second model is better or worse than the first

### Later ideas
Object tracking and counting, ONNX/TensorRT export with a speed comparison, heatmaps of what the model attends to.

## 6. Setup commands

Run in PowerShell from the project folder:

```powershell
py -3.14 -m venv C:\dev\yolo-lab\.venv
C:\dev\yolo-lab\.venv\Scripts\Activate.ps1

# Install PyTorch first, from the CUDA index. The default Windows package may be CPU-only.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install ultralytics streamlit streamlit-webrtc python-dotenv pytest

python -c "import torch; print(torch.cuda.is_available())"
```

Once M1 exists, start the app with `streamlit run app.py`. Record the working versions in `requirements.txt` after M0.

## 7. Things to watch for

| Risk | What to do |
|---|---|
| Out of GPU memory while training (8 GB) | Start with `yolo26n`, image size 640, batch 8; lower the batch if needed |
| Training hangs or crashes on Windows | Start it from a script with an `if __name__ == "__main__":` guard; try `workers=0` |
| Online YOLO26 guides disagree about NMS | Current docs say NMS is on by default and `nms=False` turns it off; some pages use `end2end` instead. Check against the installed version |
| Great training scores, poor real results | Look for overfitting or near-duplicate images shared between train and validation |
| Webcam blocked | Open the app on `localhost` and allow camera access in both the browser and Windows |
| Private photos committed to git | Keep personal images in the external data folder, never in `samples/` |

## 8. Next step

Start with **M0**, then **M1**.

## References

- [YOLO26 models](https://docs.ultralytics.com/models/yolo26/)
- [NMS and end-to-end detection](https://docs.ultralytics.com/guides/end2end-detection)
- [Ultralytics Streamlit guide](https://docs.ultralytics.com/guides/streamlit-live-inference)
- [PyTorch install selector](https://pytorch.org/get-started/locally/)
