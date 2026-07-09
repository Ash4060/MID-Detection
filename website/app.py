import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
from src.model_builder import MedicalDiseaseModel
from src.gradcam import GradCAMExplainer
from src.config import config

app = Flask(__name__)

# FIX 1: Use absolute path so Flask always finds the static folder properly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Define transform for inference
inference_transform = A.Compose([
    A.Resize(config.IMG_SIZE, config.IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# Lazy load models to save memory
models_dict = {}

def load_model(scan_type: str) -> torch.nn.Module:
    """Loads and caches the requested PyTorch model."""
    if scan_type in models_dict:
        return models_dict[scan_type]
    
    num_classes = len(config.BRAIN_CLASSES) if scan_type == 'brain' else len(config.CHEST_CLASSES)
    model = MedicalDiseaseModel(model_name='resnet50', num_classes=num_classes, pretrained=False)
    
    # In production, replace with actual saved weights path
    weights_path = os.path.join(config.MODEL_DIR, f"{scan_type}_best_model.pth")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=config.DEVICE))
    
    model.to(config.DEVICE)
    model.eval()
    models_dict[scan_type] = model
    return model

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    scan_type = request.form.get('model_type', 'brain') # Updated to match 'model_type' from index.html
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # 1. Read and Process Image
        image = cv2.imread(filepath)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Keep copy for GradCAM visualization
        rgb_img_float = cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE)) / 255.0
        
        # Transform for model
        input_tensor = inference_transform(image=image)['image'].unsqueeze(0).to(config.DEVICE)

        # 2. Predict
        model = load_model(scan_type)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)
            
        classes = config.BRAIN_CLASSES if scan_type == 'brain' else config.CHEST_CLASSES
        predicted_class = classes[predicted_idx.item()]
        confidence_score = round(confidence.item() * 100, 2)
        
        # FIX 2: Calculate probabilities for all classes so the UI bars work
        class_probabilities = {classes[i]: round(probabilities[i].item() * 100, 2) for i in range(len(classes))}

        # 3. Generate Grad-CAM
        explainer = GradCAMExplainer(model, model.get_target_layer())
        heatmap_img = explainer.generate_heatmap(input_tensor, rgb_img_float)
        
        # Make sure the Grad-CAM image is saved exactly where HTML expects it: 'cam_filename'
        heatmap_filename = f"cam_{filename}"
        heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
        
        heatmap_bgr = cv2.cvtColor((heatmap_img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(heatmap_path, heatmap_bgr)

        return render_template('result.html', 
                               original_img=filename, 
                               heatmap_img=heatmap_filename,
                               prediction=predicted_class, 
                               confidence=confidence_score,
                               scan_type=scan_type.upper(),
                               probabilities=class_probabilities)

if __name__ == '__main__':
    app.run(debug=True, port=5000)