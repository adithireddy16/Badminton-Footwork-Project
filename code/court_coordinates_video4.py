import cv2
import json

VIDEO_PATH = "video/video4.mp4"
OUTPUT_PATH = "court_points_video4.json"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Could not read video frame.")

points = []
display_frame = frame.copy()

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append([int(x), int(y)])

            cv2.circle(
                display_frame,
                (x, y),
                6,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display_frame,
                str(len(points)),
                (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

            print(f"Corner {len(points)}:", points[-1])

cv2.namedWindow("Video 4 Court")
cv2.setMouseCallback(
    "Video 4 Court",
    mouse_callback
)

while True:
    cv2.imshow("Video 4 Court", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and len(points) == 4:
        with open(OUTPUT_PATH, "w") as file:
            json.dump(points, file, indent=4)

        print("Video 4 court points saved.")
        break

    if key == ord("q"):
        break

cv2.destroyAllWindows()