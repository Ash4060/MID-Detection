import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, Dict
from .model_builder import MedicalDiseaseModel
from .config import config

class MedicalPredictor:
    """Production pipeline to evaluate individual imagery file uploads securely."""
    
    def __init__(self, scan_type: str, model_name: str = "resnet50"):
        self.scan_type = scan_type.lower()
        self.classes = [c.lower() for c in (config.BRAIN_CLASSES if self.scan_type == 'brain' else config.CHEST_CLASSES)]
        
        # Build network structure
        self.model = MedicalDiseaseModel(model_name=model_name, num_classes=len(self.classes), pretrained=False)
        weights_path = os.path.join(config.MODEL_DIR, f"{self.scan_type}_best_model.pth")
        
        if os.path.exists(weights_path):
            self.model.load_state_dict(torch.load(weights_path, map_location=config.DEVICE))
        else:
            print(f"Warning: Model checkpoint file missing at {weights_path}. Running with random weights.")
            
        self.model.to(config.DEVICE)
        self.model.eval()
        
        # Standard validation transform sequence
        self.transform = A.Compose([
            A.Resize(config.IMG_SIZE, config.IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    def predict_image(self, img_path: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Runs full inference on single input file.
        Returns:
            Tuple: (Predicted String Label, Confidence Score Percentage, Complete Probability Map)
        """
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image at path: {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        augmented = self.transform(image=image)
        input_tensor = augmented['image'].unsqueeze(0).to(config.DEVICE)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)
            
        pred_label = self.classes[predicted_idx.item()]
        conf_score = probabilities[predicted_idx.item()].item() * 100.0
        
        prob_map = {self.classes[i]: float(probabilities[i].item() * 100.0) for i in range(len(self.classes))}
        
        return pred_label.upper(), round(conf_score, 2), prob_map