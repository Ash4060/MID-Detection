import torch
import torch.nn as nn
from torchvision import models
from typing import Optional

class MedicalDiseaseModel(nn.Module):
    """
    Transfer Learning Model Builder for Medical Images.
    Supports ResNet50, DenseNet121, and EfficientNet-B0.
    """
    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True):
        """
        Args:
            model_name (str): Architecture name ('resnet50', 'densenet121', 'efficientnet_b0').
            num_classes (int): Number of output classes (e.g., 4 for MRI, 2 for X-Ray).
            pretrained (bool): Whether to use ImageNet weights.
        """
        super(MedicalDiseaseModel, self).__init__()
        self.model_name = model_name.lower()
        
        if self.model_name == 'resnet50':
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=weights)
            num_ftrs = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes)
            )
            
        elif self.model_name == 'densenet121':
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.densenet121(weights=weights)
            num_ftrs = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes)
            )
            
        elif self.model_name == 'efficientnet_b0':
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            num_ftrs = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes)
            )
        else:
            raise ValueError(f"Model {model_name} not supported.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_target_layer(self) -> nn.Module:
        """Returns the final convolutional layer for Grad-CAM."""
        if self.model_name == 'resnet50':
            return self.backbone.layer4[-1]
        elif self.model_name == 'densenet121':
            return self.backbone.features[-1]
        elif self.model_name == 'efficientnet_b0':
            return self.backbone.features[-1]