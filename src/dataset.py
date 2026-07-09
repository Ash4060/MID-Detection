import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

class MedicalImageDataset(Dataset):
    """
    Custom PyTorch Dataset for loading Medical Images (MRI / X-Ray).
    """
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[A.Compose] = None):
        """
        Args:
            image_paths (List[str]): List of file paths to images.
            labels (List[int]): Corresponding integer labels.
            transform (A.Compose, optional): Albumentations transformation pipeline.
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # Fallback basic transform if none provided
            basic_transform = A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
            image = basic_transform(image=image)['image']

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label