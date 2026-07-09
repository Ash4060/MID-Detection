import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from src.data_loader import MedicalDataLoaderFactory
from src.config import config

# Ensure the models directory exists
os.makedirs(config.MODEL_DIR, exist_ok=True)

def train_and_save(scan_type='brain', epochs=3):
    print(f"\n{'='*40}")
    print(f" 🚀 STARTING TRAINING: {scan_type.upper()} SCAN")
    print(f"{'='*40}")
    
    # 1. Load Data
    try:
        train_loader, val_loader, _, _ = MedicalDataLoaderFactory.create_loaders(scan_type)
        if len(train_loader.dataset) == 0:
            print(f"❌ Error: No processed images found for {scan_type}! Please run Notebook 04 first.")
            return
    except Exception as e:
        print(f"❌ DataLoader Error: {e}")
        return

    # 2. Build ResNet50 Model
    print(f"[*] Building ResNet50 Neural Network...")
    num_classes = len(config.BRAIN_CLASSES) if scan_type == 'brain' else len(config.CHEST_CLASSES)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    
    # Modify final layer for our specific diseases
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(config.DEVICE)

    # 3. Setup Optimizer and Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    save_path = os.path.join(config.MODEL_DIR, f"{scan_type}_best_model.pth")

    # 4. Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        print(f"\nEpoch {epoch+1}/{epochs}...")
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass (Learning)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
            if batch_idx % 5 == 0:  # Print progress every 5 batches
                print(f"  -> Batch {batch_idx}: Loss = {loss.item():.4f}")

        # Save the model weights after the epoch completes
        torch.save(model.state_dict(), save_path)
        print(f"✅ SUCCESS: Saved knowledge to {save_path}")

if __name__ == '__main__':
    # We will run a quick 3-epoch training for Brain MRI
    train_and_save('brain', epochs=3)
    
    # Uncomment the line below if you also want to train the Chest X-Ray model right now
    # train_and_save('chest', epochs=3)
    
    print("\n🎉 All training complete! You can now start your Flask website.")