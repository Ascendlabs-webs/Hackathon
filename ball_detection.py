"""
Real-time Ball Detection using YOLOv8n with evaluation mode for
Precision, Recall, F1, and combined-score benchmarking.

Detection pipeline (live / video file):
    1. Load YOLOv8n once at startup (COCO-pretrained, class 32 = sports ball).
    2. Per frame: inference → bounding boxes + confidences.
    3. Draw boxes, scores, center points; overlay running FPS.
    4. Performance knobs: --imgsz, --half, --skip-frames, --conf, --iou.

Evaluation mode (--evaluate):
    1. Load test images + YOLO-format .txt annotations from a folder.
    2. Run detection on each image.
    3. Compute Precision, Recall, F1 @ IoU threshold (default 0.5).
    4. Report avg FPS and a combined score = w_f1*F1 + w_fps*normalized_FPS.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tunable evaluation weights (change these to suit your scoring priorities)
# ---------------------------------------------------------------------------
W_F1   = 0.7   # weight for F1 score in the combined metric
W_FPS  = 0.3   # weight for normalised FPS in the combined metric
# Reference FPS for normalisation (assumes 60 is an excellent real-time rate).
REF_FPS = 60.0

# COCO class index for "sports ball"
COCO_SPORTS_BALL_ID = 32

# Rolling FPS window
FPS_WINDOW = 30


# ---------------------------------------------------------------------------
# 1. Model loading
# ---------------------------------------------------------------------------
def load_model(model_path="yolov8n.pt", imgsz=640, half=False):
    """Load a YOLOv8 model (ultralytics) and configure it.

    Args:
        model_path: Path to .pt weights (default yolov8n.pt auto-downloads).
        imgsz:      Inference image size (pixels).
        half:       Use FP16 half-precision if hardware supports it.

    Returns:
        ultralytics.YOLO model instance.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)

    if half:
        import torch
        model.model.half()

    # Warm up with a dummy forward pass so the first real frame is fast.
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model(dummy, verbose=False)

    return model


# ---------------------------------------------------------------------------
# 2. Per-frame inference
# ---------------------------------------------------------------------------
def run_inference(model, frame, conf_thresh=0.25, iou_thresh=0.45,
                  imgsz=640):
    """Run YOLO detection on a single BGR frame, filtering for sports balls.

    Args:
        model:       Loaded YOLO model.
        frame:       BGR image (numpy array).
        conf_thresh: Confidence threshold.
        iou_thresh:  NMS IoU threshold.
        imgsz:       Resize dimension for inference (keeps aspect ratio).

    Returns:
        List of detections: [(x1, y1, x2, y2, confidence), ...]
        Each box is in pixel coordinates of the original frame.
    """
    results = model(frame, conf=conf_thresh, iou=iou_thresh,
                    imgsz=imgsz, verbose=False)

    detections = []
    if len(results) == 0 or results[0].boxes is None:
        return detections

    boxes = results[0].boxes  # ultralytics Boxes object
    if boxes is None or len(boxes) == 0:
        return detections

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        if cls_id != COCO_SPORTS_BALL_ID:
            continue
        conf = float(boxes.conf[i])
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        detections.append((x1, y1, x2, y2, conf))

    return detections


# ---------------------------------------------------------------------------
# 3. Drawing
# ---------------------------------------------------------------------------
def draw_detections(frame, detections, fps_text=""):
    """Draw bounding boxes, confidence scores, centre points, and FPS.

    Args:
        frame:       BGR image (modified in-place).
        detections:  List from run_inference().
        fps_text:    FPS string to overlay.

    Returns:
        The annotated frame (same object as input).
    """
    for (x1, y1, x2, y2, conf) in detections:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # Bounding box (green)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Centre dot (red)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        # Confidence label
        label = f"Ball {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # FPS overlay (yellow, top-left)
    if fps_text:
        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return frame


# ---------------------------------------------------------------------------
# 4. FPS calculator (rolling average)
# ---------------------------------------------------------------------------
class FPSMeter:
    """Rolling-window FPS meter over the last N frames."""
    def __init__(self, window=FPS_WINDOW):
        self.window = window
        self.timestamps = []

    def update(self):
        now = time.perf_counter()
        self.timestamps.append(now)
        # Keep only recent timestamps
        while len(self.timestamps) > self.window:
            self.timestamps.pop(0)
        return self.fps

    @property
    def fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# 5. Evaluation helpers
# ---------------------------------------------------------------------------
def compute_iou(box_a, box_b):
    """IoU between two boxes in (x1, y1, x2, y2) format."""
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_yolo_annotation(txt_path, img_w, img_h):
    """Load a YOLO-format .txt annotation file.

    Format per line: class_id x_center y_center width height
    (all normalised 0-1).

    Returns:
        List of (x1, y1, x2, y2) in pixel coordinates.
    """
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, xc, yc, w, h = parts
            xc, yc, w, h = float(xc), float(yc), float(w), float(h)
            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h
            boxes.append((x1, y1, x2, y2))
    return boxes


def evaluate(dataset_path, model, conf_thresh=0.25, iou_thresh=0.45,
             iou_thresh_eval=0.5, imgsz=640, half=False):
    """Run evaluation over a folder of images + YOLO .txt annotations.

    The folder should contain:
        image.jpg (or .png, etc.)
        image.txt  (YOLO-format annotation)

    Args:
        dataset_path:   Path to folder with images + .txt annotations.
        model:          Loaded YOLO model.
        conf_thresh:    Detection confidence threshold.
        iou_thresh:     NMS IoU threshold.
        iou_thresh_eval: IoU threshold to count a true positive.
        imgsz:          Inference image size.
        half:           FP16 flag.

    Returns:
        dict with precision, recall, f1, avg_fps, combined_score.
    """
    # Collect all image files in the folder
    img_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    img_paths = sorted([
        p for p in Path(dataset_path).iterdir()
        if p.suffix.lower() in img_extensions
    ])
    if not img_paths:
        print(f"No images found in {dataset_path}")
        sys.exit(1)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    fps_meter = FPSMeter(window=len(img_paths))  # average over whole set
    frame_count = 0

    print(f"Evaluating on {len(img_paths)} images ...\n")

    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h_img, w_img = frame.shape[:2]

        # Ground truth
        txt_path = img_path.with_suffix(".txt")
        gt_boxes = load_yolo_annotation(str(txt_path), w_img, h_img)

        fps_meter.update()
        dets = run_inference(model, frame, conf_thresh, iou_thresh,
                             imgsz)
        fps_meter.update()
        frame_count += 1

        # Match predictions to ground truth
        matched_gt = [False] * len(gt_boxes)
        tp = 0
        fp = 0

        for det in dets:
            det_box = det[:4]
            best_iou = 0.0
            best_idx = -1
            for j, gt in enumerate(gt_boxes):
                if matched_gt[j]:
                    continue
                iou = compute_iou(det_box, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            if best_iou >= iou_thresh_eval and best_idx >= 0:
                tp += 1
                matched_gt[best_idx] = True
            else:
                fp += 1

        fn = len(gt_boxes) - sum(matched_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # Progress
        if frame_count % 50 == 0:
            print(f"  Processed {frame_count}/{len(img_paths)}")

    avg_fps = fps_meter.fps
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    # Normalised FPS (cap at REF_FPS)
    norm_fps = min(avg_fps / REF_FPS, 1.0)
    combined = W_F1 * f1 + W_FPS * norm_fps

    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "avg_fps":   avg_fps,
        "combined":  combined,
        "total_images": len(img_paths),
        "true_positives":  total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
    }


# ---------------------------------------------------------------------------
# 6. CLI and main
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Real-time Ball Detection with YOLOv8n"
    )
    # Source
    parser.add_argument("--source", "-s", type=str, default="webcam",
                        help="'webcam' or path to a video file.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam device index (default: 0).")
    # Model
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="YOLO weights path (default: yolov8n.pt).")
    # Performance knobs
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640).")
    parser.add_argument("--half", action="store_true",
                        help="Use FP16 half-precision inference.")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every N-th frame (0 = process all).")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold (default: 0.45).")
    # Evaluation
    parser.add_argument("--evaluate", type=str, default=None,
                        help="Path to dataset folder for evaluation mode.")
    parser.add_argument("--iou-eval", type=float, default=0.5,
                        help="IoU threshold for counting a true positive in "
                             "evaluation (default: 0.5).")
    parser.add_argument("--output-csv", type=str, default=None,
                        help="Optional CSV path to save evaluation results.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # --- Load model once ---------------------------------------------------
    print(f"Loading model {args.model} ...")
    model = load_model(args.model, args.imgsz, args.half)
    print("Model ready.\n")

    # --- Evaluation mode ---------------------------------------------------
    if args.evaluate:
        results = evaluate(
            dataset_path=args.evaluate,
            model=model,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            iou_thresh_eval=args.iou_eval,
            imgsz=args.imgsz,
            half=args.half,
        )
        print("\n" + "=" * 50)
        print("   EVALUATION RESULTS")
        print("=" * 50)
        print(f"  Images evaluated:    {results['total_images']}")
        print(f"  True Positives:      {results['true_positives']}")
        print(f"  False Positives:     {results['false_positives']}")
        print(f"  False Negatives:     {results['false_negatives']}")
        print(f"  Precision:           {results['precision']:.4f}")
        print(f"  Recall:              {results['recall']:.4f}")
        print(f"  F1 Score:            {results['f1']:.4f}")
        print(f"  Average FPS:         {results['avg_fps']:.1f}")
        print(f"  Combined Score:      {results['combined']:.4f}")
        print(f"    (weights: F1={W_F1}, FPS={W_FPS})")
        print("=" * 50)

        if args.output_csv:
            with open(args.output_csv, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=results.keys())
                writer.writeheader()
                writer.writerow(results)
            print(f"\nResults saved to {args.output_csv}")
        return

    # --- Live / video mode -------------------------------------------------
    if args.source.lower() == "webcam":
        cap = cv2.VideoCapture(args.camera)
        source_name = f"Webcam [{args.camera}]"
    else:
        cap = cv2.VideoCapture(args.source)
        source_name = args.source

    if not cap.isOpened():
        print(f"Error: Cannot open source '{source_name}'.")
        sys.exit(1)

    # Read first frame to get dimensions
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot read from source.")
        sys.exit(1)

    print(f"Source: {source_name}")
    print(f"Model:  {args.model}")
    print(f"imgsz:  {args.imgsz}  |  half: {args.half}")
    print(f"conf:   {args.conf}  |  iou: {args.iou}")
    print(f"skip:   {args.skip_frames}")
    print("Press Q or ESC to quit.\n")

    fps_meter = FPSMeter()
    frame_count = 0
    skip_counter = 0

    while True:
        if skip_counter > 0:
            skip_counter -= 1
            ret = cap.grab()  # skip without decoding
            if not ret:
                break
            continue

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        fps_meter.update()
        detections = run_inference(model, frame, args.conf, args.iou,
                                   args.imgsz)
        fps_meter.update()

        current_fps = fps_meter.fps
        fps_text = f"FPS: {current_fps:.1f}"
        frame = draw_detections(frame, detections, fps_text)

        # Console log (overwrite same line)
        if detections:
            balls_str = "; ".join(
                f"({int((x1+x2)//2)},{int((y1+y2)//2)}):{c:.2f}"
                for (x1,y1,x2,y2,c) in detections
            )
            print(f"  Frame {frame_count} | {fps_text} | Balls: {balls_str}", end="    \r")
        else:
            print(f"  Frame {frame_count} | {fps_text} | No ball", end="    \r")

        cv2.imshow("Ball Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        # Frame skipping: after processing, skip N frames
        if args.skip_frames > 0:
            skip_counter = args.skip_frames

    print("\n")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
