import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from typing import Tuple

class GradCAMExplainer:
    """Generates Grad-CAM heatmaps for model interpretability."""
    
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.cam = GradCAM(model=self.model, target_layers=[self.target_layer])

    def generate_heatmap(self, input_tensor: torch.Tensor, original_image: np.ndarray) -> np.ndarray:
        """
        Generates the heatmap overlay on the original image.
        
        Args:
            input_tensor (torch.Tensor): Preprocessed image tensor of shape (1, C, H, W).
            original_image (np.ndarray): Original RGB image normalized to [0, 1].
            
        Returns:
            np.ndarray: Image with Grad-CAM heatmap applied.
        """
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=None)[0, :]
        visualization = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
        return visualization