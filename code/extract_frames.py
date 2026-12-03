import cv2
import os
from pathlib import Path

VIDEO_FOLDER = "./video"
OUTPUT_FOLDER = "./frames"
FRAME_INTERVAL = 30

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

video_extensions = (".mp4", ".avi", ".mov", ".mkv")

for video_file in os.listdir(VIDEO_FOLDER):
    if not video_file.lower().endswith(video_extensions):
        continue

    video_path = os.path.join(VIDEO_FOLDER, video_file)
    video_name = Path(video_file).stem

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_file)
        continue

    output_path = os.path.join(OUTPUT_FOLDER, video_name)
    os.makedirs(output_path, exist_ok=True)

    frame_number = 0
    saved_frames = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % FRAME_INTERVAL == 0:
            filename = os.path.join(
                output_path,
                f"frame_{frame_number:06d}.jpg"
            )

            cv2.imwrite(filename, frame)
            saved_frames += 1

        frame_number += 1

    cap.release()

    print(f"{video_file}: saved {saved_frames} frames")

print("Frame extraction completed.")