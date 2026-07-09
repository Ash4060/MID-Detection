import os
import cv2
import shutil
from sklearn.model_selection import train_test_split
from typing import List, Tuple
from .config import config

class MedicalImagePreprocessor:
    """Handles raw folder crawling, train-val-test splitting, and image resizing."""
    
    @staticmethod
    def process_brain_mri() -> None:
        """Processes Brain MRI raw structure (Training/Testing) into unified processed/."""
        raw_base = os.path.join(config.DATA_DIR, "brain_mri", "raw")
        proc_base = os.path.join(config.DATA_DIR, "brain_mri", "processed")
        classes = ["glioma", "meningioma", "notumor", "pituitary"]
        
        # Collect all training samples for a stratified validation split
        train_val_paths: List[Tuple[str, str]] = []
        for cls in classes:
            train_dir = os.path.join(raw_base, "Training", cls)
            if os.path.exists(train_dir):
                for f in os.listdir(train_dir):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        train_val_paths.append((os.path.join(train_dir, f), cls))
                        
        if not train_val_paths:
            print("[-] No Brain MRI raw training images found. Skipping split compilation.")
            return

        # Stratified train/val split (85% train, 15% validation)
        paths, labels = zip(*train_val_paths)
        train_paths, val_paths, _, _ = train_test_split(
            paths, labels, test_size=0.15, stratify=labels, random_state=42
        )
        
        # Process splits
        MedicalImagePreprocessor._save_processed_set(train_paths, "train", proc_base)
        MedicalImagePreprocessor._save_processed_set(val_paths, "val", proc_base)
        
        # Process test split directly from raw/Testing
        test_paths: List[Tuple[str, str]] = []
        for cls in classes:
            test_dir = os.path.join(raw_base, "Testing", cls)
            if os.path.exists(test_dir):
                for f in os.listdir(test_dir):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        test_paths.append((os.path.join(test_dir, f), cls))
        
        t_paths, _ = zip(*test_paths) if test_paths else ([], [])
        MedicalImagePreprocessor._save_processed_set(t_paths, "test", proc_base)

    @staticmethod
    def process_chest_xray() -> None:
        """Processes Chest X-Ray raw structure (train/val/test) into unified processed/."""
        raw_base = os.path.join(config.DATA_DIR, "chest_xray", "raw")
        proc_base = os.path.join(config.DATA_DIR, "chest_xray", "processed")
        splits = ["train", "val", "test"]
        classes = ["NORMAL", "PNEUMONIA"]
        
        for split in splits:
            split_paths = []
            for cls in classes:
                split_dir = os.path.join(raw_base, split, cls)
                if os.path.exists(split_dir):
                    for f in os.listdir(split_dir):
                        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                            split_paths.append(os.path.join(split_dir, f))
            if split_paths:
                MedicalImagePreprocessor._save_processed_set(split_paths, split, proc_base)

    @staticmethod
    def _save_processed_set(filepaths: List[str], split_name: str, out_base: str) -> None:
        """Resizes images and saves them directly into the standard structure folder."""
        for path in filepaths:
            # Handle class naming dynamically from directory name
            cls_name = os.path.basename(os.path.dirname(path)).lower()
            target_dir = os.path.join(out_base, split_name, cls_name)
            os.makedirs(target_dir, exist_ok=True)
            
            img = cv2.imread(path)
            if img is not None:
                # Resize keeping standard 3 channels
                resized_img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
                target_path = os.path.join(target_dir, os.path.basename(path))
                cv2.imwrite(target_path, resized_img)

if __name__ == "__main__":
    print("[*] Launching Data Preprocessing Pipeline...")
    MedicalImagePreprocessor.process_brain_mri()
    MedicalImagePreprocessor.process_chest_xray()
    print("[+] Preprocessing Complete.")