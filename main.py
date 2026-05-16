import cv2
from ultralytics import YOLO
import cvzone

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    # Detect objects
    results = model(img, stream=True)

    for r in results:
        boxes = r.boxes

        for box in boxes:

            # Bounding box
            x1, y1, x2, y2 = box.xyxy[0]

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1

            # Draw rectangle
            cvzone.cornerRect(img, (x1, y1, w, h))

            # Confidence
            conf = round(float(box.conf[0]), 2)

            # Class name
            cls = int(box.cls[0])

            classNames = model.names

            label = f'{classNames[cls]} {conf}'

            # Put text
            cvzone.putTextRect(
                img,
                label,
                (max(0, x1), max(35, y1)),
                scale=1,
                thickness=1
            )

    # Show output
    cv2.imshow("Object Detection", img)

    # Exit button
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()