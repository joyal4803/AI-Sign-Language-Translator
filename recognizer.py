import cv2
import pandas as pd
import numpy as np
import mediapipe as mp


CSV_PATH = "dataset/landmarks.csv"
data = pd.read_csv(CSV_PATH)
labels = data["label"].values
features = data.drop("label", axis=1).values

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def extract_features(landmarks, handedness_label):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    
    if handedness_label == "Left":
        coords[:, 0] = 1.0 - coords[:, 0]

    
    coords -= coords[0]

    
    scale = max(coords[:, 0].ptp(), coords[:, 1].ptp()) + 1e-6
    coords[:, :2] /= scale

    return coords.flatten()

def classify(landmarks, handedness):
    flat = extract_features(landmarks, handedness)
    dists = np.linalg.norm(features - flat, axis=1)
    idx = np.argmin(dists)
    if dists[idx] < 0.5:   
        return labels[idx]
    return "Unknown"

def main():
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hl, hd in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = classify(hl.landmark, hd.classification[0].label)
                cv2.putText(frame, label, (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Recognizer", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
