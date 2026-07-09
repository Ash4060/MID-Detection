import albumentations as A
from albumentations.pytorch import ToTensorV2
from .config import config

class MedicalImageAugmentation:
    """Defines the Albumentations augmentation pipelines for training and validation."""
    
    @staticmethod
    def get_train_transforms() -> A.Compose:
        """Robust augmentations to prevent overfitting on medical images."""
        return A.Compose([
            A.Resize(config.IMG_SIZE, config.IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2, brightness_limit=0.1, contrast_limit=0.1),
            
            # Updated syntax for newer Albumentations versions
            A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.GaussNoise(p=0.2),
            
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    @staticmethod
    def get_valid_transforms() -> A.Compose:
        """Standard preprocessing for validation/testing."""
        return A.Compose([
            A.Resize(config.IMG_SIZE, config.IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])