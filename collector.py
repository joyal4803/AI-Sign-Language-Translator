# collect_dataset.py
"""
Step 1: Collector – capture your own hand-gesture samples.
- Asks for label in console (e.g., Yes, No, Hello, Fist).
- Captures N samples automatically while gesture is shown.
- Saves cropped images -> dataset/images/<label>/
- Saves normalized 63-dim landmarks -> dataset/landmarks.csv
"""

import os
import csv
import time
import cv2
import numpy as np
import mediapipe as mp


ROOT = 'dataset'
IMG_DIR = os.path.join(ROOT, 'images')
CSV_PATH = os.path.join(ROOT, 'landmarks.csv')
NUM_SAMPLES = 200   

os.makedirs(IMG_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def extract_features(landmarks, handedness_label: str):
    """
    Convert 21 landmarks -> 63 normalized numbers
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    
    if handedness_label == 'Left':
        coords[:, 0] = 1.0 - coords[:, 0]

    
    coords -= coords[0]

    
    scale = max(coords[:, 0].ptp(), coords[:, 1].ptp()) + 1e-6
    coords[:, :2] /= scale

    return coords.flatten()

def save_sample(frame, hand_landmarks, handedness_label, label):
    """Save cropped image and CSV row."""
    h, w, _ = frame.shape

    
    xs = [lm.x * w for lm in hand_landmarks.landmark]
    ys = [lm.y * h for lm in hand_landmarks.landmark]
    x_min, x_max = int(max(0, min(xs))), int(min(w, max(xs)))
    y_min, y_max = int(max(0, min(ys))), int(min(h, max(ys)))
    pad = 20
    x_min = max(0, x_min - pad); y_min = max(0, y_min - pad)
    x_max = min(w, x_max + pad); y_max = min(h, y_max + pad)

    crop = frame[y_min:y_max, x_min:x_max]
    ts = int(time.time() * 1000)
    img_dir = os.path.join(IMG_DIR, label)
    os.makedirs(img_dir, exist_ok=True)
    img_name = f'{label}_{ts}.jpg'
    img_path = os.path.join(img_dir, img_name)
    cv2.imwrite(img_path, crop)

    
    feats = extract_features(hand_landmarks.landmark, handedness_label)

    
    write_header = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            header = ['label'] + [f'f{i}' for i in range(len(feats))]
            writer.writerow(header)
        writer.writerow([label] + feats.tolist())

def main():
    
    label = input("Enter gesture label (e.g., Yes, No, Hello, Fist): ").strip()
    print(f"📸 Collecting {NUM_SAMPLES} samples for '{label}'...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    saved = 0
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while saved < NUM_SAMPLES:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hl, hd in zip(results.multi_hand_landmarks, results.multi_handedness):
                    mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                    handed = hd.classification[0].label
                    save_sample(frame, hl, handed, label)
                    saved += 1
                    print(f"✅ Saved {saved}/{NUM_SAMPLES}", end="\r")

            cv2.putText(frame, f"Collecting '{label}' {saved}/{NUM_SAMPLES}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow("Collector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    print(f"\n🎉 Done! Collected {saved} samples for '{label}'.")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
