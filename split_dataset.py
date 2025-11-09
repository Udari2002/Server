import os
import shutil
from pathlib import Path
import random

def split_dataset(source_images, source_labels, output_dir, train_ratio=0.8):
    """
    Split images and labels into train/val sets
    """
    # Create directories
    train_img_dir = Path(output_dir) / "images" / "train"
    val_img_dir = Path(output_dir) / "images" / "val"
    train_lbl_dir = Path(output_dir) / "labels" / "train"
    val_lbl_dir = Path(output_dir) / "labels" / "val"
    
    for dir in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        dir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = list(Path(source_images).glob("*.jpg")) + \
                  list(Path(source_images).glob("*.png"))
    
    # Shuffle
    random.shuffle(image_files)
    
    # Split
    split_idx = int(len(image_files) * train_ratio)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    print(f"Total images: {len(image_files)}")
    print(f"Training: {len(train_images)}")
    print(f"Validation: {len(val_images)}")
    
    # Copy files
    for img_path in train_images:
        # Copy image
        shutil.copy(img_path, train_img_dir / img_path.name)
        # Copy label
        label_path = Path(source_labels) / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, train_lbl_dir / f"{img_path.stem}.txt")
    
    for img_path in val_images:
        shutil.copy(img_path, val_img_dir / img_path.name)
        label_path = Path(source_labels) / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, val_lbl_dir / f"{img_path.stem}.txt")
    
    print("✅ Dataset split complete!")

# Run the split
split_dataset(
    source_images=r"d:\Smart trash bin\Server\raw_images",
    source_labels=r"d:\Smart trash bin\Server\raw_labels",
    output_dir=r"d:\Smart trash bin\Server\dataset"
)