import cv2
import json
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "runs/detect/train-3/weights/best.pt"
VIDEO_PATH = "video/video4.mp4"
COURT_POINTS_PATH = "court_points_video4.json"
OUTPUT_PATH = "output/six_corner_output.mp4"

CONFIDENCE = 0.20

with open(COURT_POINTS_PATH, "r") as file:
    court_points = np.array(
        json.load(file),
        dtype=np.float32
    )

if court_points.shape != (4, 2):
    raise ValueError("Expected four court corner coordinates.")

top_left, top_right, bottom_right, bottom_left = court_points

center_x = (
    top_left[0] + top_right[0]
    + bottom_left[0] + bottom_right[0]
) / 4

center_y = (
    top_left[1] + top_right[1]
    + bottom_left[1] + bottom_right[1]
) / 4

def classify_position(x, y):
    inside = cv2.pointPolygonTest(
        court_points.reshape((-1, 1, 2)),
        (float(x), float(y)),
        False
    )

    if inside < 0:
        return "Uncertain"

    side = "Left" if x < center_x else "Right"
    depth = "Front-Court" if y < center_y else "Back-Court"

    return f"{side} {depth}"

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

frame_number = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            detections.append((x1, y1, x2, y2))

    # Assign consistent display labels within each frame.
    detections.sort(key=lambda b: (b[0], b[1]))

    for index, (x1, y1, x2, y2) in enumerate(detections[:2]):
        player_name = ["Player A", "Player B"][index]

        foot_x = (x1 + x2) // 2
        foot_y = y2

        zone = classify_position(foot_x, foot_y)

        label = f"{player_name}: {zone}"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    frame_number += 1
    writer.write(frame)

    if frame_number % 100 == 0:
        print("Processed frames:", frame_number)

cap.release()
writer.release()

print("Video processing completed.")
print("Output:", OUTPUT_PATH)