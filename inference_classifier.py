import pickle
import cv2
import mediapipe as mp
import numpy as np
import time

# Load trained model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Initialize video capture
cap = cv2.VideoCapture(0)  # Change to 1 or 2 if needed

# Initialize Mediapipe Hands module
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

# Define labels dictionary
labels_dict = {
    0: 'hello', 1: 'iloveyou'
}

# Variables for word storage and timing
current_sign = None
sign_start_time = None
sentence = ""

while True:
    data_aux = []
    x_left, y_left = [], []
    x_right, y_right = [], []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            is_left = handedness.classification[0].label == "Left"
            x_list, y_list = (x_left, y_left) if is_left else (x_right, y_right)

            for landmark in hand_landmarks.landmark:
                x_list.append(landmark.x)
                y_list.append(landmark.y)

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

        # Normalize coordinates for left hand
        if x_left and y_left:
            for i in range(21):
                data_aux.append(x_left[i] - min(x_left))
                data_aux.append(y_left[i] - min(y_left))
        else:
            data_aux.extend([0] * 42)  # If no left hand, pad with zeros

        # Normalize coordinates for right hand
        if x_right and y_right:
            for i in range(21):
                data_aux.append(x_right[i] - min(x_right))
                data_aux.append(y_right[i] - min(y_right))
        else:
            data_aux.extend([0] * 42)  # If no right hand, pad with zeros

        # Ensure feature vector length is always 84
        if len(data_aux) == 84:
            prediction = model.predict([np.asarray(data_aux)])
            predicted_idx = int(prediction[0])

            # Get the predicted character
            predicted_character = labels_dict.get(predicted_idx, "Unknown")

            # Check if it's the same sign as before
            if predicted_character == current_sign:
                # If the sign has been held for 1 second, check for duplicate
                if time.time() - sign_start_time >= 1:
                    last_word = sentence.split()[-1] if sentence else None
                    
                    # **Check if it's different from the last word before adding**
                    if last_word != predicted_character:
                        sentence += " " + predicted_character
                    current_sign = None  # Reset for the next detection
            else:
                # New sign detected, reset timer
                current_sign = predicted_character
                sign_start_time = time.time()

            # Draw bounding box around the detected hand
            x1, y1 = int(min(x_left + x_right) * W) - 10, int(min(y_left + y_right) * H) - 10
            x2, y2 = int(max(x_left + x_right) * W) + 10, int(max(y_left + y_right) * H) + 10

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

    # Split sentence into multiple lines when it exceeds a certain width
    max_width = W - 100  # Keep some padding from the edges
    words = sentence.split()
    lines = []
    current_line = ""

    for word in words:
        test_line = current_line + " " + word if current_line else word
        text_size = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]

        if text_size[0] < max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    # Display the sentence at the bottom of the frame in **red**
    y_position = H - 50
    for line in reversed(lines):
        cv2.putText(frame, line, (50, y_position), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        y_position -= 40  # Move up for the next line

    cv2.imshow('Sign Language Detector', frame)

    # Wait for keypress
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break  # Quit the application
    elif key == ord('c'):
        sentence = ""  # Clear sentence

cap.release()
cv2.destroyAllWindows()
