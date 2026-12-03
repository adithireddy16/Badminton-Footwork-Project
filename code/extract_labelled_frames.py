import cv2
import os

VIDEO_PATH = "output/six_corner_output.mp4"
OUTPUT_FOLDER = "labelled_frames"
FRAME_INTERVAL = 30

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

frame_number = 0
saved_frames = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % FRAME_INTERVAL == 0:
        filename = os.path.join(
            OUTPUT_FOLDER,
            f"labelled_frame_{frame_number:06d}.jpg"
        )

        cv2.imwrite(filename, frame)
        saved_frames += 1

    frame_number += 1

cap.release()

print("Labelled-frame extraction completed.")
print("Frames processed:", frame_number)
print("Frames saved:", saved_frames)
print("Output folder:", OUTPUT_FOLDER)