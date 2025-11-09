from ultralytics import YOLO
import torch

# Check if GPU available
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load pre-trained model
# This model already knows about shapes, edges, patterns
model = YOLO("yolov8n.pt")

print("🎯 Starting fine-tuning for Smart Trash Bin...")
print("=" * 60)

# Fine-tune the model
results = model.train(
    # Dataset configuration
    data="trash_config.yaml",
    
    # Training duration
    epochs=100,              # Train for 100 cycles
    patience=20,             # Stop if no improvement for 20 epochs
    
    # Image settings
    imgsz=640,              # Resize images to 640x640
    
    # Batch size (adjust based on your RAM/GPU)
    batch=16,               # Process 16 images at once
                           # Lower this to 8 or 4 if out of memory
    
    # Learning rate (how fast model learns)
    lr0=0.01,              # Initial learning rate
    lrf=0.01,              # Final learning rate
    
    # Augmentation (create variations of images)
    hsv_h=0.015,           # Hue variation
    hsv_s=0.7,             # Saturation variation
    hsv_v=0.4,             # Value variation
    degrees=10.0,          # Random rotation ±10 degrees
    translate=0.1,         # Random shift 10%
    scale=0.5,             # Random zoom 50%
    flipud=0.0,            # No vertical flip
    fliplr=0.5,            # 50% chance horizontal flip
    
    # Output
    project="runs/detect",  # Save results here
    name="smart_trash_bin", # Experiment name
    exist_ok=True,         # Overwrite if exists
    
    # Performance
    device=0,              # Use GPU 0 (use 'cpu' if no GPU)
    workers=4,             # Number of CPU workers
    
    # Visualization
    plots=True             # Generate training plots
)

print("=" * 60)
print("✅ Training complete!")
print(f"📁 Results saved in: runs/detect/smart_trash_bin")