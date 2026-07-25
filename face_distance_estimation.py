"""
Monocular Face Distance Estimation
===================================
Estimate the distance (depth Z) and off-centre angle (theta) of a face
from a single 2D camera image or live webcam feed.

Mathematical model (pinhole camera)
-----------------------------------
    Z  = (f * W) / w_px          — depth in metres
    th = arctan((x - c_x) / f)   — deviation angle in degrees

    f     = focal length (pixels)        [configurable, default 700]
    W     = average real-world face width [configurable, default 0.15 m]
    w_px  = face width measured in the image (pixels)
    x     = face centre x-coordinate (pixels)
    c_x   = image centre x-coordinate (pixels)

Usage
-----
    # Live webcam (default)
    python face_distance_estimation.py

    # Static image
    python face_distance_estimation.py --image path/to/face.jpg

    # Calibration helper
    python face_distance_estimation.py --calibrate
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# User-configurable constants
# ---------------------------------------------------------------------------
DEFAULT_FOCAL_LENGTH = 700.0          # pixels — replace after calibration
DEFAULT_FACE_WIDTH   = 0.15           # metres  (~15 cm for a typical adult)
FACE_WIDTH_RANGE     = (0.14, 0.16)   # typical human variation

# ---------------------------------------------------------------------------
# Face-detection back-end
# ---------------------------------------------------------------------------
# We try MediaPipe Face Detection first (much better accuracy).  If the
# `mediapipe` package is not installed we silently fall back to OpenCV's
# Haar cascade classifier (haarcascade_frontalface_default.xml must be
# present in the same directory as this script).
try:
    import mediapipe as mp
    _MP_FD = mp.solutions.face_detection
    _HAS_MP = True
except ImportError:
    _HAS_MP = False

_HAAR_PATH = os.path.join(os.path.dirname(__file__),
                          "haarcascade_frontalface_default.xml")


def detect_face(frame, mp_detector=None):
    """Detect the most prominent face and return its bounding box.

    Args:
        frame:       BGR image (np.ndarray).
        mp_detector: A pre-created MediaPipe FaceDetection instance, or None.

    Returns:
        tuple (x, y, w, h) in pixel coordinates, or None if no face found.
    """
    # ---------- MediaPipe path (preferred) ---------------------------------
    if _HAS_MP and mp_detector is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_detector.process(rgb)
        if results.detections:
            det = results.detections[0]                # highest-confidence face
            box = det.location_data.relative_bounding_box
            h_img, w_img, _ = frame.shape
            x = int(box.xmin * w_img)
            y = int(box.ymin * h_img)
            w = int(box.width * w_img)
            h = int(box.height * h_img)
            return (x, y, w, h)

    # ---------- Haar cascade fallback --------------------------------------
    if not os.path.exists(_HAAR_PATH):
        return None  # cascade file missing — can't detect
    cascade = cv2.CascadeClassifier(_HAAR_PATH)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        return tuple(faces[0])          # (x, y, w, h)
    return None


# ---------------------------------------------------------------------------
# Depth & angle estimation
# ---------------------------------------------------------------------------
def estimate_depth_angle(face_bbox, frame_width, frame_height,
                         focal_length=DEFAULT_FOCAL_LENGTH,
                         real_face_width=DEFAULT_FACE_WIDTH):
    """Convert a face bounding box into depth Z and deviation angle theta.

    Args:
        face_bbox:      (x, y, w, h) from the detector.
        frame_width:    Image width  in pixels.
        frame_height:   Image height in pixels.
        focal_length:   Camera focal length (pixels).
        real_face_width: Assumed real-world face width (metres).

    Returns:
        (Z_metres, theta_degrees, face_cx, face_cy)
    """
    x, y, w, h = face_bbox

    cx_img = frame_width / 2.0          # principal-point approximation
    cy_img = frame_height / 2.0

    face_cx = x + w / 2.0               # face centre
    face_cy = y + h / 2.0

    # --- Depth: Z = (f * W) / w_px ----------------------------------------
    if w <= 0:
        return (0.0, 0.0, face_cx, face_cy)
    Z = (focal_length * real_face_width) / w

    # --- Angle: theta = arctan((x - c_x) / f) ------------------------------
    theta_rad = math.atan2(face_cx - cx_img, focal_length)
    theta_deg = math.degrees(theta_rad)

    return (Z, theta_deg, face_cx, face_cy)


# ---------------------------------------------------------------------------
# Focal-length calibration helper
# ---------------------------------------------------------------------------
def calibrate_focal_length(known_width_m, known_distance_m, pixel_width_px):
    """Compute focal length in pixels from a known reference.

    Derived from the pinhole equation:
        f = (pixel_width * known_distance) / known_width

    Args:
        known_width_m:    Real-world width of calibration object (metres).
        known_distance_m: Distance of object from camera (metres).
        pixel_width_px:   Measured width of object in image (pixels).

    Returns:
        Focal length in pixels.
    """
    if known_width_m <= 0 or pixel_width_px <= 0:
        raise ValueError("Widths must be positive values.")
    return (pixel_width_px * known_distance_m) / known_width_m


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Monocular Face Distance Estimation"
    )
    parser.add_argument("--image", "-i", type=str, default=None,
                        help="Path to a static image file.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam device index (default: 0).")
    parser.add_argument("--focal-length", "-f", type=float,
                        default=DEFAULT_FOCAL_LENGTH,
                        help="Camera focal length in pixels.")
    parser.add_argument("--face-width", "-w", type=float,
                        default=DEFAULT_FACE_WIDTH,
                        help="Assumed real-world face width (metres).")
    parser.add_argument("--calibrate", action="store_true",
                        help="Run the focal-length calibration helper.")
    return parser


# ---------------------------------------------------------------------------
# Calibration mode
# ---------------------------------------------------------------------------
def run_calibration():
    """Interactive command-line calibration routine."""
    print("=" * 50)
    print("   FOCAL LENGTH CALIBRATION")
    print("=" * 50)
    print("Place an object of known width at a known distance, measure")
    print("its width in pixels (e.g. with any image editor), then enter")
    print("the three values below.\n")
    try:
        W_known = float(input("  Object real-world width (metres): "))
        Z_known = float(input("  Object distance from camera (metres): "))
        w_px = float(input("  Object width in image (pixels): "))
        f = calibrate_focal_length(W_known, Z_known, w_px)
        print(f"\n  >>> Calibrated focal length: {f:.1f} px <<<")
        print("  Pass this via --focal-length or update DEFAULT_FOCAL_LENGTH.\n")
    except (ValueError, ZeroDivisionError) as exc:
        print(f"  Error: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = build_parser()
    args = parser.parse_args()

    # ----- Calibration mode ------------------------------------------------
    if args.calibrate:
        run_calibration()
        return

    # ----- Create face detector --------------------------------------------
    mp_detector = None
    if _HAS_MP:
        mp_detector = _MP_FD.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        print("[INFO] Using MediaPipe Face Detection.")
    else:
        print("[INFO] MediaPipe not found — falling back to Haar cascade.")

    # ----- Open source (image or webcam) -----------------------------------
    cap = None
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Error: Could not load image '{args.image}'.")
            sys.exit(1)
        source_name = args.image
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"Error: Cannot open webcam index {args.camera}.")
            sys.exit(1)
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read from webcam.")
            sys.exit(1)
        source_name = f"Webcam [{args.camera}]"

    print(f"Source:  {source_name}")
    print(f"Focal length: {args.focal_length} px")
    print(f"Face width:   {args.face_width} m")
    print("Press Q or ESC to quit.\n")

    # ----- Main loop -------------------------------------------------------
    while True:
        if cap is not None:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Empty frame — stopping.")
                break

        frame_h, frame_w = frame.shape[:2]

        face_bbox = detect_face(frame, mp_detector=mp_detector)

        if face_bbox is not None:
            Z, theta, cx, cy = estimate_depth_angle(
                face_bbox, frame_w, frame_h,
                focal_length=args.focal_length,
                real_face_width=args.face_width,
            )

            # Console output (overwrites same line)
            print(f"  Depth: {Z:.2f} m  |  Angle: {theta:+.1f}\u00b0", end="    \r")

            # --- Visual overlays -------------------------------------------
            x, y, w, h = face_bbox

            # Bounding box (green)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Centre dot (red)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

            # Text overlay (yellow)
            overlay = f"Depth: {Z:.2f}m | Angle: {theta:+.1f}\u00b0"
            cv2.putText(frame, overlay, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            print("  No face detected", " " * 20, end="    \r")

        # Show frame
        cv2.imshow("Face Distance Estimation", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):               # q or ESC
            break

        # Static image mode — loop exactly once
        if args.image:
            print()
            cv2.waitKey(0)   # wait for any key
            break

    # ----- Cleanup ---------------------------------------------------------
    if cap is not None:
        cap.release()
    if mp_detector is not None:
        mp_detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
