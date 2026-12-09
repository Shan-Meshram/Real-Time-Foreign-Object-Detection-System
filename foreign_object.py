import time
import cv2
from ultralytics import YOLO

model = YOLO("model.pt")
camera = cv2.VideoCapture(0)

# Things that are allowed in the scene. Everything else counts as a foreign object.
ALLOWED = {"person"}

while True:
    ok, frame = camera.read()
    if not ok:
        break

    start = time.time()
    results = model.track(frame, conf=0.5, imgsz=480, verbose=False)
    boxes = results[0].boxes
    names = [model.names[int(c)] for c in boxes.cls]
    foreign = sorted({n for n in names if n not in ALLOWED})

    annotated = results[0].plot()
    fps = 1 / (time.time() - start)
    cv2.putText(annotated, f"FPS: {fps:.1f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if foreign:
        cv2.putText(annotated, "FOREIGN OBJECT: " + ", ".join(foreign), (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Foreign Object Demo", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        cv2.imwrite("alert.jpg", annotated)

camera.release()
cv2.destroyAllWindows()