import cv2
import json
import numpy as np

COURT_POINTS_PATH = "court_points.json"

with open(COURT_POINTS_PATH, "r") as file:
    court_points = np.array(
        json.load(file),
        dtype=np.float32
    )

if court_points.shape != (4, 2):
    raise ValueError(
        "Court points must contain exactly four [x, y] points."
    )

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
    """
    Classifies a point into a rough six-zone court region.
    The court must be calibrated for the input camera.
    """

    inside = cv2.pointPolygonTest(
        court_points.reshape((-1, 1, 2)),
        (float(x), float(y)),
        False
    )

    if inside < 0:
        return "Uncertain"

    horizontal_position = (
        "Left" if x < center_x else "Right"
    )

    if y < center_y:
        depth = "Front-Court"
    else:
        depth = "Back-Court"

    return f"{horizontal_position} {depth}"

if __name__ == "__main__":
    x = float(input("Enter foot position X: "))
    y = float(input("Enter foot position Y: "))

    print("Court zone:", classify_position(x, y))