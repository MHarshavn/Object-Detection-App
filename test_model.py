
from ultralytics import YOLO

print("=" * 50)
print("VISIONX AI - YOLO11 MODEL TEST")
print("=" * 50)

# Load pretrained YOLO11 Nano model
print("\nLoading YOLO11n...")
model = YOLO("yolo11n.pt")

print("Model loaded successfully!")

# Run object detection on sample image
print("\nRunning object detection...")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    save=True,
    verbose=True
)

# Display detected objects
result = results[0]

print("\nDETECTION RESULTS")
print("-" * 30)

for box in result.boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    class_name = result.names[class_id]

    print(f"{class_name}: {confidence:.2%}")

print("\nTotal objects detected:", len(result.boxes))
print("\nYOLO11 TEST COMPLETED SUCCESSFULLY!")
