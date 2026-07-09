import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from typing import List
from .config import config

class ModelEvaluator:
    """Evaluates the trained model and generates performance metrics."""
    
    def __init__(self, model: torch.nn.Module, test_loader: DataLoader, class_names: List[str]):
        self.model = model.to(config.DEVICE)
        self.test_loader = test_loader
        self.class_names = class_names

    def get_predictions(self):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = self.model(images)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        return np.array(all_labels), np.array(all_preds), np.array(all_probs)

    def generate_report(self):
        y_true, y_pred, y_probs = self.get_predictions()
        
        print("\n--- Classification Report ---")
        print(classification_report(y_true, y_pred, target_names=self.class_names))
        
        # Calculate AUC if binary, else multi-class AUC
        if len(self.class_names) == 2:
            auc = roc_auc_score(y_true, y_probs[:, 1])
        else:
            auc = roc_auc_score(y_true, y_probs, multi_class='ovr')
        print(f"ROC-AUC Score: {auc:.4f}\n")
        
        self.plot_confusion_matrix(y_true, y_pred)

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()