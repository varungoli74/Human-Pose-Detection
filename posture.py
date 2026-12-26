"""Side-view posture checker built on MediaPipe Pose.

Usage:
    python posture.py                      # processes everything in ./images
    python posture.py --neck-max 25 --trunk-max 15

For each photo it measures two angles from the vertical:
  neck  : shoulder -> ear   (forward head posture)
  trunk : hip -> shoulder   (leaning / slouching)
and labels the photo "good" or "poor" using simple thresholds.
Pose model: MediaPipe Pose (pretrained). The posture rules are our own.
"""
import argparse
import csv
from pathlib import Path

import cv2

from posture_geometry import classify, facing_direction, forward_angle

# MediaPipe Pose landmark indices (stable across versions)
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def _pt(lm, idx, w, h):
    p = lm.landmark[idx]
    return (p.x * w, p.y * h)          # normalised -> pixels


def _vis(lm, idx):
    return lm.landmark[idx].visibility


def pick_side(lm):
    """Use whichever side of the body the camera sees better."""
    left = sum(_vis(lm, i) for i in (L_EAR, L_SHOULDER, L_HIP))
    right = sum(_vis(lm, i) for i in (R_EAR, R_SHOULDER, R_HIP))
    return ("left", (L_EAR, L_SHOULDER, L_HIP)) if left >= right else \
           ("right", (R_EAR, R_SHOULDER, R_HIP))


def analyse(lm, w, h, neck_max=30, trunk_max=20):
    """Turn MediaPipe landmarks into angles + a good/poor label."""
    side, (ear_i, sh_i, hip_i) = pick_side(lm)
    ear, shoulder, hip = (_pt(lm, i, w, h) for i in (ear_i, sh_i, hip_i))
    nose = _pt(lm, NOSE, w, h)

    facing = facing_direction(nose, ear)
    neck = forward_angle(shoulder, ear, facing)
    trunk = forward_angle(hip, shoulder, facing)
    label, reasons = classify(neck, trunk, neck_max, trunk_max)

    warnings = []
    trunk_len = ((shoulder[0] - hip[0]) ** 2 + (shoulder[1] - hip[1]) ** 2) ** 0.5
    shoulder_gap = abs(_pt(lm, L_SHOULDER, w, h)[0] - _pt(lm, R_SHOULDER, w, h)[0])
    if trunk_len > 0 and shoulder_gap > 0.6 * trunk_len:
        warnings.append("may not be a side view; angles unreliable")
    if min(_vis(lm, ear_i), _vis(lm, sh_i), _vis(lm, hip_i)) < 0.5:
        warnings.append("low landmark visibility")

    return {"side": side, "neck_deg": round(neck, 1), "trunk_deg": round(trunk, 1),
            "label": label, "reasons": "; ".join(reasons),
            "warnings": "; ".join(warnings),
            "_points": (ear, shoulder, hip)}


def draw(image, result):
    ear, shoulder, hip = (tuple(int(v) for v in p) for p in result["_points"])
    colour = (0, 160, 0) if result["label"] == "good" else (0, 0, 220)
    scale = max(image.shape[1] / 1500, 0.6)
    line_w = max(int(scale * 3), 2)
    radius = max(int(scale * 6), 5)
    cv2.line(image, hip, shoulder, colour, line_w)
    cv2.line(image, shoulder, ear, colour, line_w)
    for p in (ear, shoulder, hip):
        cv2.circle(image, p, radius, (255, 255, 255), -1)
        cv2.circle(image, p, radius, colour, 2)
    text = (f"{result['label'].upper()}  neck {result['neck_deg']} deg  "
            f"trunk {result['trunk_deg']} deg")
    cv2.putText(image, text, (int(20 * scale), int(50 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, colour, max(int(2 * scale), 2))
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--neck-max", type=float, default=22)
    ap.add_argument("--trunk-max", type=float, default=20)
    args = ap.parse_args()

    import mediapipe as mp                    # imported here so tests don't need it
    mp_pose = mp.solutions.pose

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    files = sorted(p for p in Path(args.images).iterdir()
                   if p.suffix.lower() in IMAGE_TYPES)
    rows = []

    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      min_detection_confidence=0.5) as pose:
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                print(f"{path.name}: could not read image")
                continue
            h, w = image.shape[:2]
            res = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                print(f"{path.name}: no person detected")
                rows.append({"filename": path.name, "label": "no_detection"})
                continue
            r = analyse(res.pose_landmarks, w, h, args.neck_max, args.trunk_max)
            cv2.imwrite(str(out_dir / f"annotated_{path.name}"), draw(image.copy(), r))
            r["filename"] = path.name
            rows.append(r)
            print(f"{path.name}: {r['label']}  neck={r['neck_deg']}  "
                  f"trunk={r['trunk_deg']}  {r['warnings']}")

    cols = ["filename", "side", "neck_deg", "trunk_deg", "label", "reasons", "warnings"]
    with open(out_dir / "results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
