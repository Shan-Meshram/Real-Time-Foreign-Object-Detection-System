# Real-Time Foreign Object Detection System

A prototype that watches a live camera feed and flags any object that should not be in the scene. It uses a pretrained **YOLOv8** model for detection and **OpenCV** for camera input and on-screen display.

## How it works

```
Webcam → OpenCV reads a frame → YOLOv8 detects objects → rule: "is it allowed?" → draw boxes + alert
```

1. **OpenCV** opens the camera and reads one frame at a time.
2. **YOLOv8** (via Ultralytics) detects objects in each frame and returns a bounding box, a class name and a confidence score for each.
3. **Foreign-object rule:** classes listed in `ALLOWED` (currently only `person`) are treated as normal. Every other detected class is flagged as a foreign object.
4. The annotated frame is shown live with an FPS counter and a red alert line listing the foreign objects.

The model is **pretrained** (`model.pt`). No training was done in this project, so the model can only detect the classes it already knows. The foreign-object rule is a simple hard-coded filter on top of the detections.

## Files

| File | Purpose |
|---|---|
| `foreign_object.py` | Main demo: detects objects, flags foreign ones, shows FPS, saves snapshots |
| `app.py` | Earlier/simpler version: live detection with tracking and a total object count |
| `model.pt` | Pretrained YOLOv8 weights |
| `yolo vs opencv.odp` | Slides explaining the roles of YOLO and OpenCV |

## Requirements

- Python 3.8+
- A webcam
- Packages:

```bash
pip install ultralytics opencv-python
```

## Usage

```bash
python foreign_object.py
```

A window opens with the live camera feed.

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save the current annotated frame as `alert.jpg` |

To run `app.py` (object count only):

```bash
python app.py
```

Press `q` to quit.

## Configuration

Edit these in `foreign_object.py`:

- `ALLOWED = {"person"}`: classes that are **not** treated as foreign. Add more names to allow them (e.g. `{"person", "chair"}`). Names must match the model's class names, which `app.py` prints at startup via `model.names`.
- `conf=0.5`: minimum confidence for a detection to be kept. Lower it to catch more objects (more false alarms); raise it for fewer false alarms (may miss real objects).
- `imgsz=480`: input size the frame is resized to. Smaller is faster, larger can be more accurate.
- `cv2.VideoCapture(0)`: camera index. Use `1` for a second camera, or a file path such as `"video.mp4"` to run on a recorded video.

## Limitations

- Uses a pretrained model, so it can only recognise the object classes the model was trained on.
- "Foreign" is defined by a fixed rule (anything not in `ALLOWED`), not learned from data.
- Tested only with a webcam in a normal environment, not in industrial conditions (dust, vibration, a moving conveyor, poor lighting).
- No accuracy metrics (precision, recall, mAP) have been measured.

## Future work

- Collect and label images of real contaminants and **fine-tune** YOLOv8 on a custom dataset.
- Evaluate with precision, recall and mAP.
- Use object tracking IDs to count each object once and follow it across frames.
- Trigger an output (alarm, or an actuator such as an air-suction nozzle) when a foreign object is detected.
- Optimise for edge devices (smaller model, ONNX/TensorRT export) and support depth cameras such as Intel RealSense (commented-out starter code is in `app.py`).

## Acknowledgments

Built with [Ultralytics YOLOv8](https://docs.ultralytics.com/) and [OpenCV](https://opencv.org/). The basic webcam detection loop follows the standard Ultralytics usage pattern; the foreign-object rule, FPS display, alert overlay and snapshot key are added on top.
