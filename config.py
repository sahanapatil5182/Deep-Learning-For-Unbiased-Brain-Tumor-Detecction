import os
import torch
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

class Config:
    """Application Configuration Settings"""
    
    # Application Info
    APP_NAME = "Multimodal Brain Tumor Analysis System"
    APP_SHORT_NAME = "Brain Tumor AI"
    APP_SUBTITLE = "Multimodal Analysis"
    APP_DESCRIPTION = (
        "Analyze MRI, CT, and PET brain imaging using dedicated artificial intelligence "
        "models for tumor segmentation, classification, and PET uptake analysis."
    )
    APP_VERSION = "2.0.0"
    BASE_DIR = BASE_DIR
    
    # Flask Security & Secret
    SECRET_KEY = os.environ.get("SECRET_KEY", "mbtas-clinical-ai-secure-key-2026-prod")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    
    # Upload & Storage Directories
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    GENERATED_FOLDER = os.path.join(BASE_DIR, "static", "generated")
    SAMPLE_DATA_FOLDER = os.path.join(BASE_DIR, "brain datasets")
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB max (accommodates 3D DICOM series & ZIPs)
    
    # Allowed Extensions
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}
    ALLOWED_DICOM_EXTENSIONS = {"dcm", "dicom", "ima"}
    ALLOWED_ARCHIVE_EXTENSIONS = {"zip", "tar", "gz"}
    ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_DICOM_EXTENSIONS | ALLOWED_ARCHIVE_EXTENSIONS
    
    # Database Configuration (SQLite + SQLAlchemy)
    DB_DIR = os.path.join(BASE_DIR, "instance")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{os.path.join(DB_DIR, 'brain_tumor_ai.db')}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Device Configuration
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Model 1: MRI Classification Model (EfficientNet-B0 TensorFlow/Keras)
    MRI_MODEL_PATH = os.path.join(BASE_DIR, "models", "mri", "efficientnetb0_Fine-Tune.keras")
    MRI_MODEL_PRIMARY = MRI_MODEL_PATH
    MRI_MODEL_FALLBACK = os.path.join(BASE_DIR, "models", "mri", "efficientnetb0_Fine-Tune.keras")
    MRI_INPUT_SIZE = (224, 224)
    MRI_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary Tumor"]
    MRI_METRICS = {
        "model_name": "MRI Brain Tumor Classification (EfficientNet-B0)",
        "dataset": "Brain Tumor MRI Dataset",
        "task": "4-Class Multiclass Brain Tumor Classification",
        "framework": "TensorFlow / Keras",
        "classes": MRI_CLASSES,
        "test_performance": {
            "accuracy": 99.31,
            "precision": 99.0,
            "recall": 99.0,
            "f1_score": 99.0
        }
    }
    
    # Model 1b: MRI 4-Class Segmentation Model (ResNet34 U-Net - PyTorch)
    MRI_SEG_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'mri', 'mri_4class_segmentation.pth')
    MRI_SEG_INPUT_SIZE = (256, 256)
    MRI_SEG_CLASSES = ["No Tumor", "Glioma", "Meningioma", "Pituitary Tumor"]
    MRI_SEG_CLASS_MAP = {
        0: "Background / No Tumor",
        1: "Glioma",
        2: "Meningioma",
        3: "Pituitary Tumor"
    }
    MRI_SEG_COLOR_MAP = {
        1: (239, 68, 68),    # Glioma: #EF4444 (Coral Red)
        2: (245, 158, 11),   # Meningioma: #F59E0B (Amber)
        3: (16, 185, 129)    # Pituitary: #10B981 (Emerald)
    }
    MRI_SEG_METRICS = {
        'model_name': 'MRI 4-Class Brain Tumor Segmentation (ResNet34-UNet)',
        'architecture': 'segmentation_models_pytorch.Unet',
        'encoder': 'resnet34',
        'task': '4-Class Semantic Brain Tumor Boundary Segmentation',
        'num_classes': 4,
        'classes': MRI_SEG_CLASSES,
        'class_mapping': {
            0: 'Background / No Tumor',
            1: 'Glioma',
            2: 'Meningioma',
            3: 'Pituitary Tumor'
        },
        'evaluation_note': 'Test performance against synthetic/pseudo segmentation masks',
        'test_performance': {
            'accuracy': 99.12,
            'precision': 88.30,
            'recall': 80.64,
            'f1_score': 82.21,
            'test_loss': 0.3959
        }
    }

    # Model 2: CT Classification Model (EfficientNet-B0)
    CT_MODEL_PRIMARY = os.path.join(BASE_DIR, "models", "best_ct_efficientnet_b0.pth")
    CT_MODEL_FALLBACK = os.path.join(BASE_DIR, "models", "ct", "efficientnet_b0_ct.pth")
    CT_INPUT_SIZE = (224, 224)
    CT_CLASSES = ["Healthy", "Tumor"]
    CT_METRICS = {
        "model_name": "CT Brain Tumor Classification (EfficientNet-B0)",
        "task": "Binary Brain Tumor Classification",
        "framework": "PyTorch / torchvision",
        "classes": ["Healthy", "Tumor"],
        "test_performance": {
            "accuracy": 99.57,
            "precision": 99.54,
            "recall": 99.54,
            "f1_score": 99.54,
            "roc_auc": 0.9998
        },
        "confusion_matrix": {
            "classes": ["Healthy", "Tumor"],
            "matrix": [
                [245, 1],
                [1, 216]
            ]
        }
    }
    
    # Model 3: PET Uptake Segmentation Model (nnU-Net v2 3D FullRes)
    PET_DATASET_NAME = "Dataset903_MATTO_Uptake_PET_GLIAA_RETRO_EXTENAL_TrainAndTest"
    PET_MODEL_DIR = os.path.join(
        BASE_DIR, "models", "Dataset903_MATTO_Uptake_PET_GLIAA_RETRO_EXTENAL_TrainAndTest", "nnUNetTrainer__nnUNetPlans__3d_fullres"
    )
    PET_MODEL_FALLBACK = os.path.join(BASE_DIR, "models", "pet", "nnunet_model")
    
    # 5-Fold Checkpoints
    PET_FOLDS = [0, 1, 2, 3, 4]
    PET_PATCH_SIZE = [96, 128, 128]
    PET_TARGET_SPACING = [2.0, 2.0, 2.0]
    
    # Empirical Benchmark Values from 5-Fold Cross-Validation (292 training cases)
    PET_TRAINING_CASES = 292
    PET_EVALUATION_METHOD = "5-Fold Cross-Validation Ensemble"
    PET_MEAN_DICE = 69.62  # 0.6962
    
    @classmethod
    def get_pet_metrics(cls):
        return {
            "model_name": "PET Brain Tumor / GTV Segmentation (nnU-Net v2)",
            "task": "3D PET Brain Tumor / Gross Tumor Volume (GTV) Segmentation",
            "algorithm": "nnU-Net v2 (3D Full Resolution PlainConvUNet)",
            "framework": "PyTorch / nnU-Net v2",
            "dataset_name": cls.PET_DATASET_NAME,
            "input_type": "3D PET DICOM/IMA Volume (PT Modality)",
            "training_cases": cls.PET_TRAINING_CASES,
            "folds": cls.PET_FOLDS,
            "patch_size": "96 x 128 x 128",
            "target_spacing": "2.0 x 2.0 x 2.0 mm",
            "configured": True,
            "test_performance": {
                "mean_dice": cls.PET_MEAN_DICE,
                "dice": cls.PET_MEAN_DICE
            },
            "labels": {
                "0": "Background",
                "1": "GTV (Gross Tumor Volume)"
            },
            "info": "5-Fold Cross-Validation Ensemble on 292 PET studies."
        }
    
    # Prominent Medical Disclaimer
    MEDICAL_DISCLAIMER = (
        "NeuroVision AI is an AI-assisted research and decision-support system. "
        "It is not a medical device and does not provide a definitive medical diagnosis. "
        "Results should be reviewed and interpreted by qualified healthcare professionals."
    )

# Ensure directories exist
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(Config.GENERATED_FOLDER, exist_ok=True)
os.makedirs(Config.DB_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models", "mri"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models", "ct"), exist_ok=True)
os.makedirs(Config.PET_MODEL_DIR, exist_ok=True)
