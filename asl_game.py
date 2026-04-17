import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import random
import time

# Load trained model
model = tf.keras.models.load_model("asl_model.h5")
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Words for the game
word_list = ["CAT", "DOG", "SUN", "MOON"]
current_word = random.choice(word_list)
letter_index = 0
score = 0

# Extract landmarks
def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append(lm.x)
        coords.append(lm.y)
    return coords

# Normalize landmarks
def normalize_landmarks(landmarks):
    landmarks = np.array(landmarks).reshape(21, 2)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    return landmarks.flatten()

# Draw text helper
def draw_text(frame, text, position):
    cv2.putText(frame, text, position,
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    predicted_letter = None

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            data = extract_landmarks(handLms)
            data = normalize_landmarks(data)
            prediction = model.predict(data.reshape(1,-1))
            predicted_letter = alphabet[np.argmax(prediction)]

    # Game logic
    if predicted_letter is not None:
        target_letter = current_word[letter_index]
        if predicted_letter == target_letter:
            letter_index += 1
            score += 10
            time.sleep(0.5)  # small delay so it doesn't count multiple times

            if letter_index == len(current_word):
                print(f"Word complete! Score: {score}")
                current_word = random.choice(word_list)
                letter_index = 0

    # Display info
    draw_text(frame, f"Word: {current_word}", (10,50))
    draw_text(frame, f"Letter: {current_word[letter_index]}", (10,100))
    draw_text(frame, f"Score: {score}", (10,150))
    if predicted_letter:
        draw_text(frame, f"Predicted: {predicted_letter}", (10,200))

    cv2.imshow("ASL Game", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()