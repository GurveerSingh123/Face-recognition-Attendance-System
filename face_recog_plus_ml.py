import cv2
import os
import face_recognition
import numpy as np
from sklearn.svm import SVC
import pickle

dataset_path = 'dataset'
encoding_path = 'encodings/encodings.npy'
names_path = 'encodings/names.npy'

known_encodings = []
known_names = []
X = []
y = []

valid_ext = (".jpg", ".jpeg", ".png")

print("\nStarting encoding...\n")

for user_folder in os.listdir(dataset_path):
    user_path = os.path.join(dataset_path, user_folder)

    if not os.path.isdir(user_path):
        continue

    print(f"[USER] {user_folder}")

    for img_file in os.listdir(user_path):
        if not img_file.lower().endswith(valid_ext):
            print(f"  Skipped (not an image): {img_file}")
            continue

        img_path = os.path.join(user_path, img_file)
        img = cv2.imread(img_path)

        if img is None:
            print(f"  ERROR: Cannot read image → {img_file}")
            continue

        # Fix grayscale
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Fix 4-channel PNG
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # Convert BGR → RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        encoding = face_recognition.face_encodings(rgb)

        if encoding:
            known_encodings.append(encoding[0])
            known_names.append(user_folder)

            X.append(encoding[0])
            y.append(user_folder)

            print(f"  OK: {img_file}")
        else:
            print(f"  FAILED (no face): {img_file}")

np.save(encoding_path, known_encodings)
np.save(names_path, known_names)

print("\nEncodings saved successfully!")
print(f"Total images processed: {len(known_encodings)}")

# Train SVM
print("\nTraining SVM model...")
model = SVC(kernel="rbf", gamma="scale", probability=True)
model.fit(X, y)

with open("encodings/face_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")
