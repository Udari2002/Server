from ultralytics import YOLO
import cv2

class SmartTrashBin:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.class_bins = {
            "plastic": "Blue Bin",
            "paper": "Green Bin",
            "metal": "Yellow Bin",
            "glass": "Red Bin",
            "organic": "Brown Bin",
            "ewaste": "Special Disposal"
        }
    
    def classify_trash(self, image_path):
        """Detect and classify trash item"""
        results = self.model.predict(image_path, conf=0.6)
        
        detections = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.model.names[class_id]
                bin_type = self.class_bins[class_name]
                
                detections.append({
                    "item": class_name,
                    "confidence": confidence,
                    "bin": bin_type
                })
        
        return detections
    
    def process_trash(self, image_path):
        """Main processing function"""
        print("📸 Analyzing trash item...")
        detections = self.classify_trash(image_path)
        
        if not detections:
            print("❌ No trash detected!")
            return None
        
        # Get highest confidence detection
        best_detection = max(detections, key=lambda x: x["confidence"])
        
        print(f"✅ Detected: {best_detection['item']}")
        print(f"   Confidence: {best_detection['confidence']:.2%}")
        print(f"   🗑️  Dispose in: {best_detection['bin']}")
        
        return best_detection

# Example usage
if __name__ == "__main__":
    bin = SmartTrashBin("runs/detect/smart_trash_bin/weights/best.pt")
    
    # Process trash
    result = bin.process_trash("captured_image.jpg")
    
    # Send signal to open correct bin
    if result:
        print(f"🤖 Opening {result['bin']}...")