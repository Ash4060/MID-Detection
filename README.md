# MID Detection

## Medical Image Disease Detection System

MID Detection is a deep learning-based web application that detects diseases from medical images. The project uses PyTorch for model development and Flask for the web interface.

The system supports two types of medical images:

- Brain MRI
- Chest X-ray

---

## Features

- Brain MRI classification
  - Glioma
  - Meningioma
  - Pituitary Tumor
  - No Tumor

- Chest X-ray classification
  - Normal
  - Pneumonia

- Transfer Learning
- Image Preprocessing
- Data Augmentation
- Model Evaluation
- Grad-CAM Visualization
- Flask Web Application

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Flask
- HTML
- CSS
- Bootstrap
- JavaScript

---

## Project Structure

```text
MID-Detection/
│
├── datasets/
│   ├── brain_mri/
│   └── chest_xray/
│
├── notebooks/
├── src/
├── models/
├── website/
├── docs/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Workflow

```
Medical Image
      │
      ▼
Image Preprocessing
      │
      ▼
Data Augmentation
      │
      ▼
Model Training
      │
      ▼
Prediction
      │
      ▼
Grad-CAM Visualization
      │
      ▼
Result
```

---

## Models

The project compares multiple deep learning models, including:

- Custom CNN
- ResNet50
- DenseNet121
- EfficientNet-B0

The best-performing model is used for final predictions.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/MID-Detection.git
```

Go to the project directory:

```bash
cd MID-Detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
cd website
python app.py
```

---

## Future Improvements

- Additional disease detection
- Improved model accuracy
- User authentication
- Cloud deployment
- Mobile-friendly interface

---

## Author

**Arshad Khan**

B.Tech in Artificial Intelligence & Data Science

---
