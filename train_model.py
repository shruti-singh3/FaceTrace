import cv2
import numpy as np
from PIL import Image
import os

DATASET_PATH = "dataset"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []
label = 1

print("Training started...")

for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"Reading images of: {person_name}")

    for image_name in os.listdir(person_path):
        if image_name.lower().endswith((".jpg", ".png", ".jpeg")):
            image_path = os.path.join(person_path, image_name)
            print("Loading:", image_path)

            gray_img = Image.open(image_path).convert("L")
            img_np = np.array(gray_img, "uint8")

            faces.append(img_np)
            ids.append(label)

    label += 1

print("Total images used for training:", len(faces))

if len(faces) == 0:
    raise ValueError("No images found. Training aborted.")

recognizer.train(faces, np.array(ids))

os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/trainer.yml")

print("✅ Model trained successfully!")
print("📁 Saved at trainer/trainer.yml")




