import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

# ---------------- SETTINGS ----------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "train-3", "weights", "best.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "video", "badminton_match.mp4")
COURT_PATH = os.path.join(BASE_DIR, "court_points.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "output", "six_zone_output.mp4")

CONFIDENCE = 0.05

# ---------------- LOAD MODEL ----------------

model = YOLO(MODEL_PATH)

with open(COURT_PATH, "r") as file:
    court_points = np.array(json.load(file), dtype=np.float32)

if court_points.shape != (4, 2):
    raise ValueError("Four court corner coordinates are required.")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ---------------- COURT CLASSIFICATION ----------------

court_polygon = court_points.reshape((-1, 1, 2))

def classify_position(x, y):
    inside = cv2.pointPolygonTest(
        court_polygon, (float(x), float(y)), False
    )

    if inside < 0:
        return "Uncertain"

    # Perspective transformation to a standard court rectangle
    destination = np.array([
        [0, 0],
        [1000, 0],
        [1000, 1000],
        [0, 1000]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(court_points, destination)

    point = np.array([[[x, y]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, matrix)

    court_x, court_y = transformed[0][0]

    side = "Backhand" if court_x < 500 else "Forehand"

    if court_y < 333:
        area = "Back-Court"
    elif court_y < 666:
        area = "Side/Mid"
    else:
        area = "Front-Court"

    return f"{side} {area}"

# ---------------- VIDEO PROCESSING ----------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError("Cannot open input video.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

performance = {
    "PLAYER A": {},
    "PLAYER B": {}
}

frame_number = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=CONFIDENCE, verbose=False)

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])

            detections.append((x1, y1, x2, y2, confidence))

    # Keep the two highest-confidence detections
    detections.sort(key=lambda item: item[4], reverse=True)
    detections = detections[:2]

    # Assign display labels from left to right
    detections.sort(key=lambda item: item[0])

    for index, (x1, y1, x2, y2, confidence) in enumerate(detections):
        player = "PLAYER A" if index == 0 else "PLAYER B"

        foot_x = (x1 + x2) // 2
        foot_y = y2

        zone = classify_position(foot_x, foot_y)

        performance[player][zone] = performance[player].get(zone, 0) + 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"{player}: {zone}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    writer.write(frame)
    frame_number += 1

    if frame_number % 100 == 0:
        print("Processed frames:", frame_number)

cap.release()
writer.release()

print("\nProcessing completed!")
print("Output video:", OUTPUT_PATH)

print("\nPlayer performance:")
for player, zones in performance.items():
    print(player, zones)

with open(os.path.join(BASE_DIR, "output", "performance.json"), "w") as file:
    json.dump(performance, file, indent=4)