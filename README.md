# Real-time Ball Detection with YOLOv8n

Detect sports balls from a webcam or video file using a lightweight
YOLOv8n model (COCO-pretrained, class 32 = sports ball). Includes an
**evaluation mode** that computes Precision, Recall, F1, average FPS,
and a weighted combined score.

---

## Quick Start

```bash
pip install -r requirements.txt
```

### Live webcam

```bash
python ball_detection.py
```

### Video file

```bash
python ball_detection.py --source path/to/video.mp4
```

Press **Q** or **ESC** to quit.

---

## CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--source` / `-s` | `webcam` | `webcam` or a video file path |
| `--camera` | `0` | Webcam device index |
| `--model` | `yolov8n.pt` | YOLO weights path (auto-downloads if missing) |
| `--imgsz` | `640` | Inference image size (e.g. `416` for speed) |
| `--half` | off | Enable FP16 half-precision inference |
| `--skip-frames` | `0` | Process every N-th frame (boost effective FPS) |
| `--conf` | `0.25` | Confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |
| `--evaluate` | None | Path to evaluation dataset folder |
| `--iou-eval` | `0.5` | IoU threshold for true-positive match in eval |
| `--output-csv` | None | Save evaluation results to CSV |

### Examples

```bash
# Lower resolution for speed on CPU
python ball_detection.py --imgsz 416

# Skip frames to boost FPS on slow hardware
python ball_detection.py --skip-frames 2

# Full speed optimisations
python ball_detection.py --imgsz 416 --half --skip-frames 1 --conf 0.3
```

---

## Evaluation Mode

Evaluate detection accuracy against a test set with ground-truth
annotations.

### Annotation format (YOLO .txt)

Each image `image.jpg` must have a matching `image.txt` in the same
folder. Each line in the .txt file:

```
class_id x_center y_center width height
```

All values are **normalised 0–1** (relative to image width/height).
For ball detection the `class_id` should be `0`.

**Example `image.txt` for a 640×480 image with one ball at centre:**

```
0 0.50 0.50 0.10 0.10
```

### Run evaluation

```bash
python ball_detection.py --evaluate path/to/test_folder
```

The script scans the folder for images (`.jpg`, `.jpeg`, `.png`, `.bmp`),
loads corresponding `.txt` annotations, runs detection, and prints:

```
==================================================
   EVALUATION RESULTS
==================================================
  Images evaluated:    100
  True Positives:      85
  False Positives:     12
  False Negatives:     15
  Precision:           0.8763
  Recall:              0.8500
  F1 Score:            0.8629
  Average FPS:         45.2
  Combined Score:      0.8300
    (weights: F1=0.7, FPS=0.3)
==================================================
```

### Combined score formula

```
combined = W_F1 * F1 + W_FPS * min(avg_fps / REF_FPS, 1.0)

defaults: W_F1 = 0.7, W_FPS = 0.3, REF_FPS = 60
```

Tune these constants at the top of `ball_detection.py` to match your
accuracy-vs-speed priorities.

---

## How to Fine-tune YOLOv8n on a Custom Ball Dataset

### 1. Prepare dataset (YOLO format)

```
dataset/
├── images/
│   ├── train/
│   │   ├── img001.jpg
│   │   └── img002.jpg
│   └── val/
│       ├── img101.jpg
│       └── img102.jpg
├── labels/
│   ├── train/
│   │   ├── img001.txt
│   │   └── img002.txt
│   └── val/
│       ├── img101.txt
│       └── img102.txt
└── dataset.yaml
```

**`dataset.yaml`:**

```yaml
path: /path/to/dataset
train: images/train
val:   images/val

nc: 1
names: ["ball"]
```

### 2. Train

```bash
yolo train model=yolov8n.pt data=dataset.yaml epochs=50 imgsz=640 \
       batch=16 project=ball_detector name=exp1
```

The fine-tuned weights will be at:
`ball_detector/exp1/weights/best.pt`

### 3. Use your custom model

```bash
python ball_detection.py --model ball_detector/exp1/weights/best.pt
```

When using a custom model you may want to update `COCO_SPORTS_BALL_ID`
in the script to `0` (your model's class index) — or better, the script
can auto-detect the class name. Edit the `run_inference()` function to
keep all classes if your model is single-class.

---

## Project Structure

```
├── ball_detection.py    # Main application
├── requirements.txt     # Dependencies
└── README.md            # This file
```

## Dependencies

- **ultralytics** — YOLOv8 model loading and inference
- **opencv-python** — camera capture, image I/O, drawing
- **numpy** — array operations
