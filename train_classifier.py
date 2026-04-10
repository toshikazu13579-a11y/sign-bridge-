import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the preprocessed dataset
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

# Convert data into NumPy arrays
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Ensure correct input shape (should be 84 features per sample)
assert data.shape[1] == 84, "Feature size mismatch! Expected 84 features per sample."

# Split dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42
)

# Initialize RandomForestClassifier with tuned hyperparameters
model = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)

# Train the model
model.fit(x_train, y_train)

# Predict on test data
y_predict = model.predict(x_test)

# Calculate accuracy
score = accuracy_score(y_test, y_predict)

print(f"{score * 100:.2f}% of samples were classified correctly!")

# Save the trained model using pickle
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Model saved as model.p")
