from ultralytics import YOLO

# Load the trained model
model = YOLO("runs/detect/train-3/weights/best.pt")

# Display the classes learned by the model
print("Model classes:")
print(model.names)

# Test the model on a badminton video
results = model.predict(
    source="video/badminton_match.mp4",
    conf=0.50,
    save=True
)

print("Video testing completed!")