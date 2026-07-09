import os
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class Config:
    """Centralized configuration for the MID Detection System."""
    
    # Base Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(BASE_DIR, "datasets")
    MODEL_DIR: str = os.path.join(BASE_DIR, "models")
    
    # Dataset specific paths
    BRAIN_MRI_DIR: str = os.path.join(DATA_DIR, "brain_mri", "raw")
    CHEST_XRAY_DIR: str = os.path.join(DATA_DIR, "chest_xray", "raw")
    
    # Class Mappings
    BRAIN_CLASSES: List[str] = ("Glioma", "Meningioma", "No Tumor", "Pituitary")
    CHEST_CLASSES: List[str] = ("Normal", "Pneumonia")
    
    # Hyperparameters
    IMG_SIZE: int = 224
    BATCH_SIZE: int = 32
    EPOCHS: int = 25
    LEARNING_RATE: float = 1e-4
    PATIENCE: int = 5  # For Early Stopping
    
    # Model Configurations
    AVAILABLE_MODELS: List[str] = ("resnet50", "densenet121", "efficientnet_b0")
    DEVICE: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

config = Config()