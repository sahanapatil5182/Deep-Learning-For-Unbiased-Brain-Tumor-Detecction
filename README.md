# Multimodal Brain Tumor Analysis System

A unified, production-style medical-AI research and decision-support web application for multimodal brain imaging analysis across Magnetic Resonance Imaging (MRI), Computed Tomography (CT), and Positron Emission Tomography (PET).

---

## Medical AI Disclaimer and Purpose Notice

> **IMPORTANT**: Multimodal Brain Tumor Analysis System is an AI-assisted research and decision-support system. It is **not a medical device** and does **not provide a definitive medical diagnosis**. All findings, segmentation contours, and probability estimations must be reviewed and interpreted by qualified healthcare professionals and licensed radiologists.

---

## Key Highlights and System Features

1. **Multimodal AI Architecture**:
   - **MRI 4-Class Semantic Segmentation**: ResNet34-UNet architecture performing pixel-level segmentation across 4 discrete classes (Background, Glioma, Meningioma, and Pituitary Tumor) with color-coded masks and high-contrast 40% opacity boundary overlays.
   - **MRI 4-Class Classification**: EfficientNet-B0 classifier identifying Glioma, Meningioma, No Tumor, and Pituitary Tumor with Grad-CAM visual heatmaps.
   - **CT Binary Brain Tumor Classification**: Pre-trained EfficientNet-B0 with custom 2-class head (Healthy vs Tumor), achieving 99.57% test accuracy with calibrated softmax probability distributions.
   - **PET 3D Volume Uptake Segmentation**: 3D DICOM series ingestion (PT modality), spatial slice sorting, 3D volume reconstruction, and multi-slice interactive viewer.

2. **Strict Test Benchmark vs Patient Inference Separation**:
   - Historical test benchmarks are strictly separated from individual uploaded patient inference.
   - MRI segmentation performance is explicitly documented and labelled as test performance against synthetic/pseudo segmentation masks.
   - CT test benchmark achieves 99.57% test accuracy on held-out test splits.
   - PET metrics display pending evaluation status until formal test evaluation.

3. **Interactive Radiographic Web Viewers**:
   - Reusable medical image viewer with Zoom (0.5x to 4x), Pan, Brightness (50% to 200%), Contrast (50% to 200%), Layer Opacity (0% to 100%), and Fullscreen support.
   - Multi-slice slider navigator for 3D PET volumes with keyboard arrow key navigation.

4. **Persistent Audit History and Clinical Reports**:
   - SQLite database with SQLAlchemy ORM tracking all analysis sessions.
   - Clinical AI Analysis Report page with high-resolution PDF export and print formatting.

5. **Modern Clean Medical-AI SaaS Interface**:
   - Clean slate and white surface backgrounds, deep navy typography, and healthcare blue accents.
   - Pure Vanilla JavaScript without heavy frontend frameworks.

---

## Technology Stack

- **Frontend**: Semantic HTML5, Vanilla CSS3 (Custom Design System), Vanilla JavaScript (ES6+), Chart.js
- **Backend**: Python 3.11, Flask, Flask-CORS, SQLAlchemy ORM, SQLite
- **Machine Learning and Image Processing**: PyTorch, torchvision, segmentation-models-pytorch (smp), TensorFlow / Keras, OpenCV, Pillow, pydicom, SimpleITK, scikit-learn, NumPy

---

## Project Structure

```
Brain_Tumor_Project/
|-- app.py                         # Flask application bootstrap and blueprint registration
|-- config.py                      # System configuration, model paths, and benchmark metrics
|-- requirements.txt               # Pinned Python package dependencies
|-- README.md                      # System documentation
|
|-- models/
|   |-- mri/
|   |   |-- mri_4class_segmentation.pth    # ResNet34-UNet 4-class segmentation checkpoint
|   |   `-- efficientnetb0_Fine-Tune.keras # EfficientNet-B0 4-class classification checkpoint
|   |-- ct/
|   |   `-- efficientnet_b0_ct.pth         # EfficientNet-B0 CT classification weights
|   `-- pet/
|       `-- nnunet_model/                  # nnU-Net 3D PET model directory
|
|-- inference/
|   |-- __init__.py
|   |-- mri_inference.py           # MRI segmentation, classification, and Grad-CAM engines
|   |-- ct_inference.py            # CT EfficientNet-B0 inference engine
|   |-- pet_inference.py           # 3D PET DICOM parser and volume runner
|   `-- preprocessing.py          # Normalization and image transformation pipelines
|
|-- database/
|   |-- __init__.py
|   |-- models.py                  # SQLAlchemy Analysis record model
|   `-- database.py                # Database initialization and CRUD helpers
|
|-- routes/
|   |-- __init__.py
|   |-- system_routes.py           # System status, hardware telemetry, and page views
|   |-- mri_routes.py              # POST /api/mri/analyze (segmentation and classification)
|   |-- ct_routes.py               # POST /api/ct/analyze
|   |-- pet_routes.py              # POST /api/pet/validate and POST /api/pet/analyze
|   `-- analysis_routes.py         # GET/DELETE /api/analysis, stats, and PDF reports
|
|-- utils/
|   |-- __init__.py
|   |-- image_utils.py             # Overlays, color masks, and spatial metrics
|   |-- dicom_utils.py             # DICOM parser, CT windowing, and slice ordering
|   |-- file_utils.py              # Secure UUID filenames and upload handlers
|   |-- pdf_generator.py           # High-resolution clinical PDF report generator
|   `-- response_utils.py          # Standardized REST API JSON responses
|
|-- static/
|   |-- css/
|   |   |-- style.css              # Core medical-AI theme and layout styles
|   |   `-- dashboard.css          # Cards, viewers, KPI widgets, and report styles
|   |-- js/
|   |   |-- app.js                 # Global notifications and system telemetry
|   |   |-- viewer.js              # Medical image viewer (Zoom, Pan, Filters)
|   |   |-- dashboard.js           # Dashboard statistics and recent analyses
|   |   |-- mri.js                 # MRI dual-engine runner and spatial visualizer
|   |   |-- ct.js                  # CT classification and probability bars
|   |   `-- pet.js                 # PET DICOM series uploader and 3D slice viewer
|   `-- generated/                 # Generated masks, overlays, and slice previews
|
`-- templates/
    |-- base.html                  # Shell layout with navigation and system alerts
    |-- index.html                 # Landing page and modality selection
    |-- dashboard.html             # System dashboard with KPI metrics
    |-- mri.html                   # MRI segmentation and classification workspace
    |-- ct.html                    # CT classification workspace
    |-- pet.html                   # PET 3D reconstruction and slice navigator
    |-- report.html                # Structured clinical AI report view
    |-- history.html               # Filterable audit history table
    |-- performance.html           # Model test benchmark dashboard
    `-- about.html                 # Architecture, clinical context, and specifications
```

---

## Installation and Setup Guide

### 1. Environment Setup

Navigate to the project directory:

```bash
cd Brain_tumor_Project_final
```

Create a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Model Checkpoint Placement

Ensure the trained model checkpoints are located in the `models/` directory:

- **MRI 4-Class Segmentation**: `models/mri/mri_4class_segmentation.pth`
- **MRI Classification**: `models/mri/efficientnetb0_Fine-Tune.keras`
- **CT Classification**: `models/ct/efficientnet_b0_ct.pth`
- **PET Segmentation**: `models/pet/`

### 4. Start the Application

```bash
python app.py
```

Open your browser and navigate to:
`http://127.0.0.1:5000`

---

## Model Specifications and Test Benchmarks

### 1. MRI 4-Class Brain Tumor Segmentation Model
- **Task**: 4-Class Semantic Brain Tumor Boundary Segmentation
- **Architecture**: `segmentation_models_pytorch.Unet` (Encoder: `resnet34`, Input Channels: 3, Classes: 4)
- **Checkpoint**: `models/mri/mri_4class_segmentation.pth`
- **Class Mappings**:
  - Class 0: Background / No Tumor
  - Class 1: Glioma (#EF4444 Coral Red)
  - Class 2: Meningioma (#F59E0B Amber)
  - Class 3: Pituitary Tumor (#10B981 Emerald)
- **Input Preprocessing**: RGB format, resized to 256x256, ImageNet normalization, PyTorch tensor.
- **Inference Pipeline**: Model output logits to Softmax to Argmax, followed by nearest-neighbor interpolation to original scan dimensions.
- **Test Performance (Test performance against synthetic/pseudo segmentation masks)**:
  - Accuracy: 99.12%
  - Precision: 88.30%
  - Recall: 80.64%
  - F1 Score: 82.21%
  - Test Loss: 0.3959

### 2. MRI Brain Tumor Classification Model
- **Task**: 4-Class Brain Tumor Classification
- **Architecture**: EfficientNet-B0 (Fine-Tuned, Keras)
- **Checkpoint**: `models/mri/efficientnetb0_Fine-Tune.keras`
- **Classes**: Glioma, Meningioma, No Tumor, Pituitary Tumor
- **Explainability**: Integrated Grad-CAM saliency heatmaps with alpha-blended activation overlays.

### 3. CT Brain Tumor Classification Model
- **Task**: Binary Brain Tumor Classification (0 = Healthy, 1 = Tumor)
- **Architecture**: EfficientNet-B0 (PyTorch / torchvision)
- **Checkpoint**: `models/ct/efficientnet_b0_ct.pth`
- **Test Dataset Performance**:
  - Accuracy: 99.57%
  - Precision: 99.54%
  - Recall: 99.54%
  - F1 Score: 99.54%
  - ROC-AUC: 0.9998

### 4. PET Brain Tumor Uptake Segmentation Model
- **Task**: 3D Abnormal Metabolic Uptake / GTV Segmentation
- **Architecture**: nnU-Net v2 3D Fullres Volume Segmentation
- **Input**: 3D DICOM series (PT modality, slice sorting by spatial coordinate z)
- **Status**: Active fallback mode when full nnU-Net plans are unconfigured; non-fabricated benchmark metrics.

---

## REST API Reference

All API responses return standardized JSON structures.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Server health check and version status |
| GET | `/api/system/status` | Hardware telemetry (Compute device, RAM, CPU) |
| GET | `/api/models/status` | Live model load status (MRI, CT, PET) |
| GET | `/api/models/performance` | Model test dataset benchmark metrics |
| POST | `/api/mri/analyze` | Upload MRI scan for 4-class segmentation or classification |
| POST | `/api/ct/analyze` | Upload CT scan/DICOM for binary classification |
| POST | `/api/pet/validate` | Fast pre-validation of PET DICOM series / ZIP |
| POST | `/api/pet/analyze` | 3D PET DICOM volume reconstruction and analysis |
| GET | `/api/analysis` | List stored analyses with modality filters |
| GET | `/api/analysis/<id>` | Retrieve single analysis details |
| DELETE | `/api/analysis/<id>` | Delete analysis record and associated artifacts |
| GET | `/api/analysis/stats` | Aggregated dashboard KPI statistics |
| GET | `/api/analysis/pdf/<id>` | Generate and download high-resolution clinical PDF report |

---

## Verification and Testing

To verify the system end-to-end:

```bash
python -c "from app import create_app; app = create_app(); print('App loaded successfully!')"
```

Representative MRI scans from all four diagnostic categories (Glioma, Meningioma, Pituitary Tumor, and No Tumor) can be processed through the web interface or via the `/api/mri/analyze` endpoint.
# Deep-Learning-For-Unbiased-Brain-Tumor-Detecction
This project is used to detect brain tumors from all modalities.
