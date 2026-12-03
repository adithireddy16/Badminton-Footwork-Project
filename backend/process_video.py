import cv2
import json
import numpy as np
import os
from ultralytics import YOLO


# =========================================================
# SETTINGS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "runs",
    "detect",
    "train-3",
    "weights",
    "best.pt"
)

COURT_POINTS_PATH = os.path.join(
    BASE_DIR,
    "court_points.json"
)

CONFIDENCE = 0.05
COURT_TOLERANCE = 50
MAX_PLAYERS = 2


# =========================================================
# MOVEMENT CLASSES
# =========================================================

MOVEMENT_CLASSES = [
    "Forehand Front-Court",
    "Backhand Front-Court",
    "Forehand Side/Mid",
    "Backhand Side/Mid",
    "Forehand Back-Court",
    "Backhand Back-Court",
    "Uncertain"
]


# =========================================================
# LOAD YOLO MODEL
# =========================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

print("YOLOv8 model loaded in process_video.py")


# =========================================================
# LOAD COURT POINTS
# =========================================================

def load_court_points():

    if not os.path.exists(COURT_POINTS_PATH):
        raise FileNotFoundError(
            f"Court points file not found: {COURT_POINTS_PATH}"
        )

    with open(COURT_POINTS_PATH, "r") as file:
        data = json.load(file)

    if isinstance(data, list):
        points = data

    elif isinstance(data, dict) and "points" in data:
        points = data["points"]

    elif isinstance(data, dict) and "court_points" in data:
        points = data["court_points"]

    else:
        raise ValueError(
            "Court points not found in court_points.json"
        )

    points = np.array(
        points,
        dtype=np.float32
    )

    if points.shape != (4, 2):
        raise ValueError(
            "Exactly four court corners are required."
        )

    return points


court_points = load_court_points()

print("Court points loaded successfully!")


# =========================================================
# PERSPECTIVE TRANSFORMATION
# =========================================================

destination_points = np.array(
    [
        [0, 0],
        [1000, 0],
        [1000, 1000],
        [0, 1000]
    ],
    dtype=np.float32
)


# =========================================================
# COURT CHECK
# =========================================================

def is_inside_court(x, y):

    polygon = court_points.astype(np.int32)

    distance = cv2.pointPolygonTest(
        polygon,
        (float(x), float(y)),
        True
    )

    return distance >= -COURT_TOLERANCE


# =========================================================
# SIX-CORNER CLASSIFICATION
# =========================================================

def classify_position(x, y):

    if x < 500:
        stroke = "Backhand"
    else:
        stroke = "Forehand"

    if y < 333:
        area = "Back-Court"

    elif y < 666:
        area = "Side/Mid"

    else:
        area = "Front-Court"

    return stroke + " " + area


# =========================================================
# EMPTY PERFORMANCE REPORT
# =========================================================

def create_report():

    return {
        "Forehand Front-Court": 0,
        "Backhand Front-Court": 0,
        "Forehand Side/Mid": 0,
        "Backhand Side/Mid": 0,
        "Forehand Back-Court": 0,
        "Backhand Back-Court": 0,
        "Uncertain": 0
    }


# =========================================================
# PROCESS VIDEO
# =========================================================

def process_video(input_video, output_video):

    print()
    print("========================================")
    print("Starting six-corner video processing...")
    print("========================================")

    cap = cv2.VideoCapture(input_video)

    empty_performance = {
        "PLAYER A": create_report(),
        "PLAYER B": create_report()
    }

    if not cap.isOpened():

        print("Could not open input video.")

        return False, empty_performance

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    print("Width:", width)
    print("Height:", height)
    print("FPS:", fps)

    # -----------------------------------------------------
    # CHECK COURT COORDINATES
    # -----------------------------------------------------

    print("Court points:", court_points.tolist())

    if (
        np.any(court_points[:, 0] < 0)
        or np.any(court_points[:, 0] >= width)
        or np.any(court_points[:, 1] < 0)
        or np.any(court_points[:, 1] >= height)
    ):

        print("ERROR: Court coordinates do not match this video.")
        print("Video dimensions:", width, "x", height)
        print("Saved court points:", court_points.tolist())

        cap.release()

        return False, empty_performance

    perspective_matrix = cv2.getPerspectiveTransform(
        court_points,
        destination_points
    )

    # -----------------------------------------------------
    # CREATE OUTPUT VIDEO
    # -----------------------------------------------------

    output_directory = os.path.dirname(output_video)

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True
        )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():

        print("Could not create output video.")

        cap.release()
        out.release()

        return False, empty_performance

    # -----------------------------------------------------
    # PLAYER PERFORMANCE
    # -----------------------------------------------------

    player_performance = {
        "PLAYER A": create_report(),
        "PLAYER B": create_report()
    }

    previous_positions = {
        "PLAYER A": None,
        "PLAYER B": None
    }

    # -----------------------------------------------------
    # PROCESS FRAMES
    # -----------------------------------------------------

    frame_number = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # ---------------------------------------------
            # YOLO DETECTION
            # ---------------------------------------------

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

                    coordinates = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                    )

                    x1, y1, x2, y2 = map(
                        int,
                        coordinates
                    )

                    confidence = float(
                        box.conf[0].cpu().numpy()
                    )

                    foot_x = int(
                        (x1 + x2) / 2
                    )

                    foot_y = int(y2)

                    inside = is_inside_court(
                        foot_x,
                        foot_y
                    )

                    detections.append({
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "foot_x": foot_x,
                        "foot_y": foot_y,
                        "confidence": confidence,
                        "inside": inside
                    })

            # ---------------------------------------------
            # DEBUG INFORMATION
            # ---------------------------------------------

            if frame_number < 20 or frame_number % 100 == 0:

                print(
                    "Frame",
                    frame_number,
                    "- detections:",
                    len(detections)
                )

            # ---------------------------------------------
            # FILTER INSIDE-COURT DETECTIONS FIRST
            # ---------------------------------------------

            valid = [
                d for d in detections
                if d["inside"]
            ]

            valid.sort(
                key=lambda d: d["confidence"],
                reverse=True
            )

            # Keep the two most confident valid detections.
            valid = valid[:MAX_PLAYERS]

            if frame_number < 20:

                print(
                    "Valid inside-court detections:",
                    len(valid)
                )

                for detection in detections:

                    print(
                        "Foot position:",
                        (
                            detection["foot_x"],
                            detection["foot_y"]
                        ),
                        "| Inside court:",
                        detection["inside"]
                    )

            # ---------------------------------------------
            # ASSIGN PLAYERS
            # ---------------------------------------------

            assigned = {}

            if len(valid) >= 2:

                d1 = valid[0]
                d2 = valid[1]

                a = previous_positions["PLAYER A"]
                b = previous_positions["PLAYER B"]

                if a is None and b is None:

                    if d1["foot_x"] <= d2["foot_x"]:

                        assigned["PLAYER A"] = d1
                        assigned["PLAYER B"] = d2

                    else:

                        assigned["PLAYER A"] = d2
                        assigned["PLAYER B"] = d1

                elif a is not None and b is not None:

                    normal = (
                        np.linalg.norm(
                            np.array([
                                d1["foot_x"],
                                d1["foot_y"]
                            ]) - np.array(a)
                        )
                        +
                        np.linalg.norm(
                            np.array([
                                d2["foot_x"],
                                d2["foot_y"]
                            ]) - np.array(b)
                        )
                    )

                    swapped = (
                        np.linalg.norm(
                            np.array([
                                d2["foot_x"],
                                d2["foot_y"]
                            ]) - np.array(a)
                        )
                        +
                        np.linalg.norm(
                            np.array([
                                d1["foot_x"],
                                d1["foot_y"]
                            ]) - np.array(b)
                        )
                    )

                    if normal <= swapped:

                        assigned["PLAYER A"] = d1
                        assigned["PLAYER B"] = d2

                    else:

                        assigned["PLAYER A"] = d2
                        assigned["PLAYER B"] = d1

                else:

                    if d1["foot_x"] <= d2["foot_x"]:

                        assigned["PLAYER A"] = d1
                        assigned["PLAYER B"] = d2

                    else:

                        assigned["PLAYER A"] = d2
                        assigned["PLAYER B"] = d1

            # ---------------------------------------------
            # ASSIGN ONE PLAYER
            # ---------------------------------------------

            elif len(valid) == 1:

                d = valid[0]

                a = previous_positions["PLAYER A"]
                b = previous_positions["PLAYER B"]

                point = np.array([
                    d["foot_x"],
                    d["foot_y"]
                ])

                if a is None and b is None:

                    assigned["PLAYER A"] = d

                elif a is None:

                    distance_b = np.linalg.norm(
                        point - np.array(b)
                    )

                    if distance_b < 300:
                        assigned["PLAYER B"] = d
                    else:
                        assigned["PLAYER A"] = d

                elif b is None:

                    distance_a = np.linalg.norm(
                        point - np.array(a)
                    )

                    if distance_a < 300:
                        assigned["PLAYER A"] = d
                    else:
                        assigned["PLAYER B"] = d

                else:

                    distance_a = np.linalg.norm(
                        point - np.array(a)
                    )

                    distance_b = np.linalg.norm(
                        point - np.array(b)
                    )

                    if distance_a <= distance_b:
                        assigned["PLAYER A"] = d
                    else:
                        assigned["PLAYER B"] = d

            # ---------------------------------------------
            # PROCESS ASSIGNED PLAYERS
            # ---------------------------------------------

            for player_name, player in assigned.items():

                foot_x = player["foot_x"]
                foot_y = player["foot_y"]

                point = np.array(
                    [[[foot_x, foot_y]]],
                    dtype=np.float32
                )

                transformed = cv2.perspectiveTransform(
                    point,
                    perspective_matrix
                )

                court_x = float(
                    transformed[0][0][0]
                )

                court_y = float(
                    transformed[0][0][1]
                )

                label = classify_position(
                    court_x,
                    court_y
                )

                if label not in MOVEMENT_CLASSES:
                    label = "Uncertain"

                player_performance[player_name][label] += 1

                previous_positions[player_name] = (
                    foot_x,
                    foot_y
                )

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (player["x1"], player["y1"]),
                    (player["x2"], player["y2"]),
                    (0, 255, 0),
                    2
                )

                # Draw player name
                cv2.putText(
                    frame,
                    player_name,
                    (
                        player["x1"],
                        max(player["y1"] - 35, 25)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                # Draw movement class
                cv2.putText(
                    frame,
                    label.upper(),
                    (
                        player["x1"],
                        max(player["y1"] - 10, 50)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    2
                )

                # Draw foot position
                cv2.circle(
                    frame,
                    (foot_x, foot_y),
                    5,
                    (0, 0, 255),
                    -1
                )

            # ---------------------------------------------
            # WRITE OUTPUT FRAME
            # ---------------------------------------------

            out.write(frame)

            frame_number += 1

            if frame_number % 100 == 0:

                print(
                    "Processed frames:",
                    frame_number
                )

    except Exception:

        print("ERROR DURING VIDEO PROCESSING:")

        import traceback
        traceback.print_exc()

        cap.release()
        out.release()

        return False, player_performance

    # -----------------------------------------------------
    # RELEASE RESOURCES
    # -----------------------------------------------------

    cap.release()
    out.release()

    # -----------------------------------------------------
    # CHECK OUTPUT
    # -----------------------------------------------------

    if frame_number == 0 or not os.path.exists(output_video):

        print("ERROR: No output video was generated.")

        return False, player_performance

    # -----------------------------------------------------
    # FINAL PERFORMANCE REPORT
    # -----------------------------------------------------

    print()
    print("========================================")
    print("FINAL PLAYER PERFORMANCE")
    print("========================================")

    for player_name in ["PLAYER A", "PLAYER B"]:

        print()
        print(player_name)

        total = sum(
            player_performance[player_name].values()
        )

        print(
            "Total Footwork Frames:",
            total
        )

        for movement in MOVEMENT_CLASSES:

            print(
                movement,
                ":",
                player_performance[player_name][movement]
            )

    print()
    print("Total frames processed:", frame_number)
    print("Output video:", output_video)
    print("Video processing completed!")
    print("========================================")

    return True, player_performance