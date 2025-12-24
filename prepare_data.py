"""
Data Preparation Script for Skin Cancer Classification
Splits dataset into training (70%), validation (15%), and testing (15%) sets
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

def prepare_dataset(dataset_path, output_path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Split dataset into train, validation, and test sets
    
    Args:
        dataset_path: Path to the original dataset folder
        output_path: Path where split datasets will be saved
        train_ratio: Proportion of data for training (default: 0.7)
        val_ratio: Proportion of data for validation (default: 0.15)
        test_ratio: Proportion of data for testing (default: 0.15)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Verify ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    # Get class folders (benign, malignant)
    classes = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(classes)} classes: {[c.name for c in classes]}")
    
    # Create output directory structure
    for split in ['train', 'val', 'test']:
        for class_folder in classes:
            split_dir = output_path / split / class_folder.name
            split_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each class
    for class_folder in classes:
        class_name = class_folder.name
        print(f"\nProcessing class: {class_name}")
        
        # Get all image files
        image_files = list(class_folder.glob('*.jpg')) + \
                     list(class_folder.glob('*.jpeg')) + \
                     list(class_folder.glob('*.png')) + \
                     list(class_folder.glob('*.bmp'))
        
        print(f"  Total images: {len(image_files)}")
        
        # Shuffle files
        random.shuffle(image_files)
        
        # Calculate split indices
        total = len(image_files)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        # Split files
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        print(f"  Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
        
        # Copy files to respective folders
        for img in train_files:
            shutil.copy2(img, output_path / 'train' / class_name / img.name)
        
        for img in val_files:
            shutil.copy2(img, output_path / 'val' / class_name / img.name)
        
        for img in test_files:
            shutil.copy2(img, output_path / 'test' / class_name / img.name)
    
    print("\n" + "="*50)
    print("Dataset preparation complete!")
    print("="*50)
    
    # Print summary
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} SET:")
        for class_folder in classes:
            count = len(list((output_path / split / class_folder.name).glob('*.*')))
            print(f"  {class_folder.name}: {count} images")

if __name__ == "__main__":
    # Set paths
    original_dataset = "dataset"
    split_dataset = "dataset_split"
    
    # Prepare dataset
    prepare_dataset(
        dataset_path=original_dataset,
        output_path=split_dataset,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
