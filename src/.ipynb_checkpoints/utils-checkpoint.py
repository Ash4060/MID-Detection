import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict

def seed_everything(seed: int = 42) -> None:
    """Sets standard libraries to absolute deterministic states for reproducible training loops."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def plot_training_history(history: Dict[str, list], output_dir: str, model_name: str) -> None:
    """Plots and caches Loss and Accuracy performance metrics charts cleanly onto disk."""
    os.makedirs(output_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # Loss Chart
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'bo-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    plt.title(f'{model_name.upper()} - Cross Entropy Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy Chart
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'bo-', label='Training Acc')
    plt.plot(epochs, history['val_acc'], 'ro-', label='Validation Acc')
    plt.title(f'{model_name.upper()} - Classification Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    chart_path = os.path.join(output_dir, f"{model_name}_training_metrics.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[+] Metrics visualization chart preserved successfully at: {chart_path}")