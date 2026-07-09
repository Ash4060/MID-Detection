import os
import glob
from torch.utils.data import DataLoader
from typing import Tuple, List, Dict
from .dataset import MedicalImageDataset
from .augmentation import MedicalImageAugmentation
from .config import config

class MedicalDataLoaderFactory:
    """Discovers paths within processed/ datasets and returns configured train, val, and test data loaders."""
    
    @staticmethod
    def create_loaders(scan_type: str) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
        """
        Args:
            scan_type (str): Either 'brain' or 'chest'
        Returns:
            Tuple: (train_loader, val_loader, test_loader, class_names)
        """
        if scan_type == 'brain':
            base_dir = config.BRAIN_MRI_DIR
            class_names = [c.lower() for c in config.BRAIN_CLASSES] # Synchronized to lowercase
        elif scan_type == 'chest':
            base_dir = config.CHEST_XRAY_DIR
            class_names = [c.lower() for c in config.CHEST_CLASSES]
        else:
            raise ValueError("scan_type must be either 'brain' or 'chest'")
            
        class_to_idx: Dict[str, int] = {cls: idx for idx, cls in enumerate(class_names)}
        
        loaders = {}
        splits = ["train", "val", "test"]
        
        for split in splits:
            img_paths: List[str] = []
            labels: List[int] = []
            
            for cls in class_names:
                search_path = os.path.join(base_dir, split, cls, "*")
                found_files = glob.glob(search_path)
                
                for f in found_files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_paths.append(f)
                        labels.append(class_to_idx[cls])
            
            # Apply appropriate transforms per split mapping
            if split == "train":
                transform = MedicalImageAugmentation.get_train_transforms()
                shuffle = True
            else:
                transform = MedicalImageAugmentation.get_valid_transforms()
                shuffle = False
                
            dataset = MedicalImageDataset(img_paths, labels, transform=transform)
            loaders[split] = DataLoader(
                dataset, 
                batch_size=config.BATCH_SIZE, 
                shuffle=shuffle, 
                num_workers=2,
                pin_memory=True if config.DEVICE == "cuda" else False
            )
            
        return loaders["train"], loaders["val"], loaders["test"], class_names