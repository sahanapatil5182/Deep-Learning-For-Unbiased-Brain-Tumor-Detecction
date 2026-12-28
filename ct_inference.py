import os
import time
import logging
import torch
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
import numpy as np
from PIL import Image

from config import Config
from .preprocessing import preprocess_ct_image
from utils.dicom_utils import is_dicom_file, read_dicom_slice

logger = logging.getLogger(__name__)

# Global Singleton CT Model
_CT_MODEL = None
_CT_MODEL_LOADED = False

def get_ct_model():
    """
    Load the trained EfficientNet-B0 CT Classification model once into memory.
    """
    global _CT_MODEL, _CT_MODEL_LOADED
    
    if _CT_MODEL is not None and _CT_MODEL_LOADED:
        return _CT_MODEL

    model_path = None
    if os.path.exists(Config.CT_MODEL_PRIMARY):
        model_path = Config.CT_MODEL_PRIMARY
    elif os.path.exists(Config.CT_MODEL_FALLBACK):
        model_path = Config.CT_MODEL_FALLBACK

    if not model_path:
        logger.warning(f"CT model checkpoint not found at {Config.CT_MODEL_PRIMARY} or {Config.CT_MODEL_FALLBACK}")
        _CT_MODEL_LOADED = False
        return None

    try:
        device = torch.device(Config.DEVICE)
        # Architecture: EfficientNet-B0 with custom 2-class linear head
        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, len(Config.CT_CLASSES))
        
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        _CT_MODEL = model
        _CT_MODEL_LOADED = True
        logger.info(f"CT EfficientNet-B0 Model loaded successfully on {device} from {model_path}")
        return _CT_MODEL
    except Exception as e:
        logger.error(f"Error loading CT model from {model_path}: {e}")
        _CT_MODEL_LOADED = False
        return None

def is_ct_model_loaded() -> bool:
    return _CT_MODEL_LOADED and (_CT_MODEL is not None)

def run_ct_classification(file_path: str, analysis_id: str) -> dict:
    """
    Execute CT Brain Tumor Classification pipeline:
    1. Support JPG/JPEG/PNG or DICOM CT files.
    2. Apply brain windowing if DICOM.
    3. Preprocess to 224x224 normalized tensor.
    4. Run EfficientNet-B0 forward pass.
    5. Softmax class probabilities for Healthy vs Tumor.
    6. Measure inference time and save displayable preview.
    """
    model = get_ct_model()
    if model is None:
        raise RuntimeError("CT Classification model is not loaded or configured.")

    start_time = time.perf_counter()
    device = torch.device(Config.DEVICE)

    # 1. Read Image / DICOM
    if is_dicom_file(file_path):
        dcm_data = read_dicom_slice(file_path)
        img_input = dcm_data["display_img"]
        is_dicom = True
        metadata = dcm_data["metadata"]
    else:
        img_input = file_path
        is_dicom = False
        metadata = {"modality": "CT", "source": "Standard Image (JPG/PNG)"}

    # 2. Preprocessing
    tensor, original_rgb = preprocess_ct_image(img_input, target_size=Config.CT_INPUT_SIZE)
    tensor = tensor.to(device)

    # 3. Inference
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()  # [p_healthy, p_tumor]

    inference_time = time.perf_counter() - start_time

    # 4. Result Parsing
    classes = Config.CT_CLASSES
    prob_dict = {
        classes[0]: round(float(probs[0]), 4),
        classes[1]: round(float(probs[1]), 4)
    }
    
    pred_idx = int(np.argmax(probs))
    prediction = classes[pred_idx]
    confidence = float(probs[pred_idx])

    # 5. Save Artifacts
    out_dir = os.path.join(Config.GENERATED_FOLDER, analysis_id)
    os.makedirs(out_dir, exist_ok=True)

    preview_path = os.path.join(out_dir, "ct_preview.png")
    Image.fromarray(original_rgb).save(preview_path)
    preview_url = f"/static/generated/{analysis_id}/ct_preview.png"

    return {
        "success": True,
        "modality": "CT",
        "analysis_id": analysis_id,
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "probabilities": prob_dict,
        "inference_time": round(inference_time, 4),
        "model_name": Config.CT_METRICS["model_name"],
        "preview_url": preview_url,
        "is_dicom": is_dicom,
        "metadata": metadata,
        "test_dataset_performance": Config.CT_METRICS["test_performance"]
    }
