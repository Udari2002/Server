from fastapi import FastAPI, UploadFile, File, HTTPException
from starlette.responses import JSONResponse
from ultralytics import YOLO
import numpy as np
import cv2
from io import BytesIO
import os

# --- Configuration ---
# Set the path to your trained YOLOv8 model weights (.pt file)
# IMPORTANT: Replace 'path/to/your/best.pt' with the actual path!
MODEL_WEIGHTS_PATH = 'yolov8_trained.pt' 
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence score for a detection

# --- Initialization ---
app = FastAPI(title="Smart Trash Detector API")

try:
    # Load the custom trained model once at startup (MANDATORY for speed)
    print(f"Loading YOLOv8 model from: {MODEL_WEIGHTS_PATH}")
    yolo_model = YOLO(MODEL_WEIGHTS_PATH)
    print("YOLOv8 Model loaded successfully.")
except Exception as e:
    # Handle error if model file is missing
    print(f"Error loading model: {e}")
    yolo_model = None

@app.on_event("startup")
async def startup_event():
    if not yolo_model:
        raise RuntimeError("YOLO model failed to load. Check MODEL_WEIGHTS_PATH.")

@app.get("/")
def home():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "Smart Trash Detector API is running"}

@app.post("/analyze", tags=["Detection"])
async def analyze_image(file: UploadFile = File(...)):
    """
    Receives an image via HTTP POST from the ESP32-CAM,
    runs YOLOv8 detection, and returns the top object category.
    """
    if not yolo_model:
        raise HTTPException(status_code=500, detail="AI Model not loaded.")

    try:
        # 1. Read the image file (as bytes from ESP32)
        image_bytes = await file.read()
        
        # 2. Convert bytes to OpenCV image format
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
             raise ValueError("Could not decode image bytes.")
        
        # 3. Run YOLO inference
        # The source is the OpenCV image (NumPy array)
        results = yolo_model(image, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # 4. Process Results
        if results and len(results[0].boxes) > 0:
            # Get the result with the highest confidence
            best_box = max(results[0].boxes, key=lambda x: float(x.conf[0]))
            
            # Extract the class name and confidence
            class_id = int(best_box.cls[0])
            confidence = float(best_box.conf[0])
            object_name = yolo_model.names[class_id]

            print(f"Detected: {object_name} with confidence {confidence:.2f}")

            # 5. Return minimal JSON response for ESP32
            return JSONResponse(content={
                "object": object_name,
                "confidence": round(confidence, 2)
            })
        
        # If no object is detected above the threshold
        return JSONResponse(content={"object": "none", "message": "No object detected"})

    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
