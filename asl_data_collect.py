import cv2
import mediapipe as mp
import numpy as np
import csv
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Letters to collect
letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# How many samples per letter
samples_per_letter = 50

# Create folder to save CSV
os.makedirs("data", exist_ok=True)
csv_file = "data/asl_data.csv"

# Open CSV in write mode
with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    # Header: x0..x20, y0..y20, label
    header = [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + ["label"]
    writer.writerow(header)

    # Start webcam
    cap = cv2.VideoCapture(0)

    def extract_landmarks(hand_landmarks):
        coords = []
        for lm in hand_landmarks.landmark:
            coords.append(lm.x)
            coords.append(lm.y)
        return coords

    def normalize_landmarks(landmarks):
        landmarks = np.array(landmarks).reshape(21, 2)
        wrist = landmarks[0]
        landmarks = landmarks - wrist
        return landmarks.flatten()

    # Loop through each letter
    for letter in letters:
        print(f"Get ready! Show sign for letter: {letter}")
        count = 0
        while count < samples_per_letter:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                for handLms in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                    data = extract_landmarks(handLms)
                    data = normalize_landmarks(data)
                    # Save data + label
                    writer.writerow(list(data) + [letter])
                    count += 1
                    print(f"{letter} samples collected: {count}/{samples_per_letter}")

            # Display webcam
            cv2.imshow("ASL Data Collection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

cap.release()
cv2.destroyAllWindows()
print("Data collection complete!")