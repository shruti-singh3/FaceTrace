import cv2
import os

# Load the Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Ask for user name or ID
person_name = input("Enter the name of the person: ")

# Create a folder for the person inside 'dataset' folder
dataset_path = os.path.join("dataset", person_name)
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Start webcam
cap = cv2.VideoCapture(0)
count = 0  # Image counter

print("Starting face capture. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{dataset_path}/{person_name}_{count}.jpg", face_img)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Face Capture", frame)

    # Press 'q' to quit or stop after 50 images
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Face capture completed for {person_name}, total images: {count}")
