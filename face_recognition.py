import cv2
import numpy as np
import os

print("Starting Face Recognition System...")

# ---------- Safety Checks ----------

if not os.path.exists("haarcascade_frontalface_default.xml"):
    print("❌ Haar Cascade file not found.")
    print("Please make sure 'haarcascade_frontalface_default.xml' is present.")
    exit()

if not os.path.exists("trainer/trainer.yml"):
    print("❌ Trained model not found.")
    print("Please run train_model.py first to train the model.")
    exit()

# ---------- Load Face Detector ----------

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

# ---------- Load Trained Model ----------

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# Label mapping
labels = {1: "Shruti"}

# ---------- Start Webcam ----------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Unable to access webcam.")
    exit()

print("✅ Webcam started successfully")
print("Press 'q' to quit")

# ---------- Recognition Loop ----------

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]

        id_, confidence = recognizer.predict(face_roi)

        if confidence < 70:
            name = labels.get(id_, "Unknown")
            text = f"{name} ({int(100 - confidence)}%)"
            color = (0, 255, 0)
        else:
            text = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Face Recognition System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------- Cleanup ----------

cap.release()
cv2.destroyAllWindows()
print("Program exited cleanly")


