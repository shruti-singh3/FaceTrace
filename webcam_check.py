import cv2

# Try different backends
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # Try DirectShow

if not cap.isOpened():
    print("CAP_DSHOW failed, trying MSMF...")
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("ERROR: Webcam still not opened")
    exit()

print("Webcam opened successfully")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
