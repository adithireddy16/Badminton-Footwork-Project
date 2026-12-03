import cv2
import csv
import os
from ultralytics import YOLO

MODEL_PATH = "runs/detect/train-3/weights/best.pt"
VIDEO_PATH = "video/video4.mp4"
OUTPUT_CSV = "output/movement_analysis.csv"

os.makedirs("output", exist_ok=True)

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

previous_positions = {}
total_distances = {}

with open(OUTPUT_CSV, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Detection",
        "Center_X",
        "Center_Y",
        "Step_Distance",
        "Total_Distance"
    ])

    frame_number = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = model(frame, verbose=False)

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            for detection_number, box in enumerate(boxes):
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                center_x = (x1 + x2) // 2
                center_y = y2

                detection_id = detection_number

                step_distance = 0

                if detection_id in previous_positions:
                    old_x, old_y = previous_positions[detection_id]

                    step_distance = (
                        (center_x - old_x) ** 2
                        + (center_y - old_y) ** 2
                    ) ** 0.5

                previous_positions[detection_id] = (
                    center_x,
                    center_y
                )

                total_distances[detection_id] = (
                    total_distances.get(detection_id, 0)
                    + step_distance
                )

                writer.writerow([
                    frame_number,
                    detection_id,
                    center_x,
                    center_y,
                    round(step_distance, 2),
                    round(total_distances[detection_id], 2)
                ])

        frame_number += 1

cap.release()

print("Movement analysis completed.")
print("Results saved to:", OUTPUT_CSV)