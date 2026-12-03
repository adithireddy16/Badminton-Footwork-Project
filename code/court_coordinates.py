import cv2
import json
import os

image_path = os.path.join(os.getcwd(), "frame_3000.jpg")
output_path = os.path.join(os.getcwd(), "court_points.json")

image = cv2.imread(image_path)

if image is None:
    print("ERROR: frame_3000.jpg was not found.")
    print("Place frame_3000.jpg in your main project folder.")
    raise SystemExit(1)

points = []
display_image = image.copy()

print("Click the four court corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")
print("Press S to save, R to reset, or Q to quit.")

def select_point(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        point = [int(x), int(y)]
        points.append(point)

        cv2.circle(display_image, (x, y), 5, (0, 0, 255), -1)

        cv2.putText(
            display_image,
            str(len(points)),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

        print("Point", len(points), ":", point)

cv2.namedWindow("Court Corners")
cv2.setMouseCallback("Court Corners", select_point)

while True:
    cv2.imshow("Court Corners", display_image)
    key = cv2.waitKey(1) & 0xFF


    if key == ord("s") and len(points) == 4:
        with open(output_path, "w") as file:
            json.dump(points, file, indent=4)
        print("Saved court points:", points)
        break

    elif key == ord("r"):
        points.clear()
        display_image = image.copy()
        print("Reset. Select the four corners again.")
    elif key == ord("q"):
        print("Exited without saving.")
        break


cv2.destroyAllWindows()
