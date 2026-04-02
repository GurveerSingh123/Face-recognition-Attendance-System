import cv2
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
from rules import apply_rules
import pickle

# Load trained model
with open("encodings/face_model.pkl", "rb") as f:
    model = pickle.load(f)

print("Opening camera using MSMF backend...")

# Use MSMF backend
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("ERROR: Camera not opening.")
    exit()

attendance_log = []
recently_seen = {}

print("Starting Camera... Press q to QUIT")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Camera Error: Empty frame received!")
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb_frame, model="hog")
    encodings = face_recognition.face_encodings(rgb_frame, faces)

    visible_names = []

    for (top, right, bottom, left), face_enc in zip(faces, encodings):

        pred = model.predict([face_enc])[0]
        proba = max(model.predict_proba([face_enc])[0])

        name = pred if proba >= 0.45 else "Unknown"
        visible_names.append(name)

        if name != "Unknown":
            current_time = datetime.now().strftime("%H:%M")
            already = name in [x[0] for x in attendance_log]
            last_seen = recently_seen.get(name, 9999)

            if not already:
                status = apply_rules(True, current_time, False)
                attendance_log.append([name, current_time, status])
                recently_seen[name] = 0
            else:
                status = "Already Marked"
                recently_seen[name] = 0
        else:
            status = apply_rules(False, None, False)

        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, f"{name} ({status})", (left, top-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    for n in list(recently_seen.keys()):
        if n not in visible_names:
            recently_seen[n] += 1
            if recently_seen[n] > 30:
                del recently_seen[n]

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(attendance_log, columns=["Name", "Time", "Status"])
df.to_csv("attendance/attendance.csv", index=False)

print("Attendance saved successfully!")
