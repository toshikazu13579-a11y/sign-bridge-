import os
import pickle
import cv2
import mediapipe as mp

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './data'

data = []
labels = []

for dir_ in os.listdir(DATA_DIR):  
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):  
        data_aux = []
        
        x_left, y_left = [], []
        x_right, y_right = [], []

        img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                is_left = handedness.classification[0].label == "Left"
                x_list, y_list = (x_left, y_left) if is_left else (x_right, y_right)

                for landmark in hand_landmarks.landmark:
                    x_list.append(landmark.x)
                    y_list.append(landmark.y)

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

            data.append(data_aux)
            labels.append(dir_)

# Save preprocessed data
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Data extraction complete! Saved to data.pickle")
