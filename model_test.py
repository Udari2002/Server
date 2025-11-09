from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

# Load your trained model
model = YOLO("runs/detect/smart_trash_bin/weights/best.pt")

# Test on a single image
print("🔍 Testing model...")

results = model.predict(
    source="test_images/mixed_trash.jpg",
    conf=0.5,          # Confidence threshold (50%)
    save=True,         # Save image with boxes
    show_labels=True,  # Show class names
    show_conf=True     # Show confidence scores
)

# Print detections
for result in results:
    boxes = result.boxes
    for box in boxes:
        # Get detection info
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]
        coordinates = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        
        print(f"✅ Detected: {class_name}")
        print(f"   Confidence: {confidence:.2%}")
        print(f"   Location: {coordinates}")
        print()

print("📁 Results saved in: runs/detect/predict/")