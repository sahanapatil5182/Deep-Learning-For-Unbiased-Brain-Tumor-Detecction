import os
import io
import time
import json
import zipfile
import logging
import numpy as np
import torch
from PIL import Image
import cv2
import tensorflow as tf
import keras

from config import Config
from .preprocessing import preprocess_mri_image, preprocess_mri_segmentation

logger = logging.getLogger(__name__)

# Singletons
_MRI_MODEL = None
_MRI_MODEL_LOADED = False
_GRAD_MODEL = None

_MRI_SEG_MODEL = None
_MRI_SEG_MODEL_LOADED = False


def _load_keras_model_with_compat(model_path: str):
    """
    Load Keras EfficientNet-B0 model with cross-version deserialization compatibility.
    Handles Keras 3.8 -> 3.14 nested output_layers formatting differences if needed.
    """
    try:
        model = keras.models.load_model(model_path)
        logger.info(f"Loaded MRI classification model directly from {model_path}")
        return model
    except Exception as direct_err:
        logger.warning(f"Direct Keras model loading encountered: {direct_err}. Attempting normalized config load...")

    with zipfile.ZipFile(model_path, "r") as z:
        cfg = json.loads(z.read("config.json"))

    # Normalize functional output_layers if nested
    layers = cfg.get("config", {}).get("layers", [])
    for layer in layers:
        if layer.get("class_name") == "Functional":
            inner_cfg = layer.get("config", {})
            out_layers = inner_cfg.get("output_layers")
            if isinstance(out_layers, list) and len(out_layers) == 1 and isinstance(out_layers[0], list):
                inner_cfg["output_layers"] = out_layers[0]

    model = keras.saving.deserialize_keras_object(cfg)
    model.load_weights(model_path)
    logger.info(f"Loaded MRI classification model via normalized config deserialization from {model_path}")
    return model


def get_mri_model():
    """
    Load the trained EfficientNet-B0 4-Class MRI Classification model into memory once.
    """
    global _MRI_MODEL, _MRI_MODEL_LOADED
    
    if _MRI_MODEL is not None and _MRI_MODEL_LOADED:
        return _MRI_MODEL

    model_path = None
    if os.path.exists(Config.MRI_MODEL_PRIMARY):
        model_path = Config.MRI_MODEL_PRIMARY
    elif os.path.exists(Config.MRI_MODEL_FALLBACK):
        model_path = Config.MRI_MODEL_FALLBACK

    if not model_path:
        logger.warning(f"MRI classification model checkpoint not found at {Config.MRI_MODEL_PRIMARY} or {Config.MRI_MODEL_FALLBACK}")
        _MRI_MODEL_LOADED = False
        return None

    try:
        model = _load_keras_model_with_compat(model_path)
        dummy_inp = np.zeros((1, 224, 224, 3), dtype=np.float32)
        _ = model(dummy_inp)

        _MRI_MODEL = model
        _MRI_MODEL_LOADED = True
        logger.info(f"MRI EfficientNet-B0 Model loaded and warmed up successfully from {model_path}")
        return _MRI_MODEL
    except Exception as e:
        logger.error(f"Error loading MRI classification model from {model_path}: {e}", exc_info=True)
        _MRI_MODEL_LOADED = False
        return None


def is_mri_model_loaded() -> bool:
    return _MRI_MODEL_LOADED and (_MRI_MODEL is not None)


def get_mri_segmentation_model():
    """
    Load the trained 4-Class U-Net (ResNet-34) MRI Segmentation model into memory once.
    Classes: 0=Background / No Tumor, 1=Glioma, 2=Meningioma, 3=Pituitary Tumor
    """
    global _MRI_SEG_MODEL, _MRI_SEG_MODEL_LOADED
    
    if _MRI_SEG_MODEL is not None and _MRI_SEG_MODEL_LOADED:
        return _MRI_SEG_MODEL

    model_path = Config.MRI_SEG_MODEL_PATH
    if not os.path.exists(model_path):
        logger.warning(f"MRI segmentation checkpoint not found at {model_path}")
        _MRI_SEG_MODEL_LOADED = False
        return None

    try:
        import segmentation_models_pytorch as smp
        device = Config.DEVICE
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=4,
            activation=None
        )
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)
            
        model.to(device)
        model.eval()

        # Warm up
        with torch.no_grad():
            dummy = torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device)
            _ = model(dummy)

        _MRI_SEG_MODEL = model
        _MRI_SEG_MODEL_LOADED = True
        logger.info(f"MRI 4-Class ResNet34-UNet Segmentation Model loaded successfully from {model_path}")
        return _MRI_SEG_MODEL
    except Exception as e:
        logger.error(f"Error loading MRI segmentation model from {model_path}: {e}", exc_info=True)
        _MRI_SEG_MODEL_LOADED = False
        return None


def is_mri_segmentation_model_loaded() -> bool:
    return _MRI_SEG_MODEL_LOADED and (_MRI_SEG_MODEL is not None)


def _get_gradcam_submodel(model):
    """
    Cache and return submodel for Grad-CAM feature map extraction from top_conv.
    """
    global _GRAD_MODEL
    if _GRAD_MODEL is not None:
        return _GRAD_MODEL

    try:
        eff = model.get_layer("efficientnetb0")
        target_conv_layer = eff.get_layer("top_conv")
        grad_model = tf.keras.models.Model(
            inputs=eff.inputs,
            outputs=[target_conv_layer.output, eff.output]
        )
        _GRAD_MODEL = grad_model
        return _GRAD_MODEL
    except Exception as e:
        logger.error(f"Failed to create Grad-CAM submodel: {e}")
        return None


def generate_mri_gradcam(model, image_batch: np.ndarray, original_rgb: np.ndarray, pred_idx: int) -> np.ndarray:
    """
    Generate Grad-CAM visual explainability overlay for the predicted MRI class.
    """
    try:
        grad_model = _get_gradcam_submodel(model)
        if grad_model is None:
            return None

        with tf.GradientTape() as tape:
            conv_out, eff_out = grad_model(image_batch)
            tape.watch(conv_out)
            
            x = eff_out
            for layer in model.layers[2:]:
                x = layer(x)
            loss = x[:, pred_idx]

        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_output_0 = conv_out[0]
        
        cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_output_0), axis=-1).numpy()
        cam = np.maximum(cam, 0)
        
        cam_max = np.max(cam)
        if cam_max > 1e-10:
            cam = cam / cam_max
        else:
            cam = np.zeros_like(cam)

        h, w = original_rgb.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(original_rgb, 0.6, heatmap_rgb, 0.4, 0)
        return overlay
    except Exception as e:
        logger.warning(f"Grad-CAM generation failed: {e}", exc_info=True)
        return None


def run_mri_classification(image_input, analysis_id: str) -> dict:
    """
    Execute MRI Brain Tumor Classification pipeline:
    1. Preprocess to 224x224 RGB image batch.
    2. Run EfficientNet-B0 forward pass.
    3. Compute calibrated softmax probabilities across 4 classes.
    4. Generate Grad-CAM visual heatmap overlay on top_conv.
    5. Save original MRI and Grad-CAM overlay artifacts.
    6. Return classification response.
    """
    model = get_mri_model()
    if model is None:
        raise RuntimeError("MRI Classification model is not loaded or configured.")

    start_time = time.perf_counter()

    # 1. Preprocessing
    image_batch, original_rgb = preprocess_mri_image(image_input, target_size=Config.MRI_INPUT_SIZE)

    # 2. Forward inference pass
    preds = model(image_batch, training=False).numpy()[0]
    inference_time = time.perf_counter() - start_time

    # 3. Result parsing
    classes = Config.MRI_CLASSES
    pred_idx = int(np.argmax(preds))
    prediction = classes[pred_idx]
    confidence = float(preds[pred_idx]) * 100.0

    prob_dict = {
        cls_name: round(float(preds[i]) * 100.0, 2)
        for i, cls_name in enumerate(classes)
    }

    # 4. Save Artifacts in static/generated/<analysis_id>/
    out_dir = os.path.join(Config.GENERATED_FOLDER, analysis_id)
    os.makedirs(out_dir, exist_ok=True)

    original_save_path = os.path.join(out_dir, "original_mri.png")
    Image.fromarray(original_rgb).save(original_save_path)
    original_url = f"/static/generated/{analysis_id}/original_mri.png"

    # 5. Grad-CAM Explainability Overlay
    overlay_rgb = generate_mri_gradcam(model, image_batch, original_rgb, pred_idx)
    overlay_url = None
    if overlay_rgb is not None:
        overlay_save_path = os.path.join(out_dir, "gradcam_overlay.png")
        Image.fromarray(overlay_rgb).save(overlay_save_path)
        overlay_url = f"/static/generated/{analysis_id}/gradcam_overlay.png"

    return {
        "success": True,
        "modality": "MRI",
        "task_type": "classification",
        "analysis_id": analysis_id,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "probabilities": prob_dict,
        "inference_time": round(inference_time, 4),
        "model_name": Config.MRI_METRICS["model_name"],
        "original_url": original_url,
        "overlay_url": overlay_url,
        "test_dataset_performance": Config.MRI_METRICS["test_performance"]
    }


def run_mri_segmentation(image_input, analysis_id: str) -> dict:
    """
    Execute 4-Class MRI Brain Tumor Segmentation pipeline (ResNet34 U-Net):
    Classes:
      0 = Background / No Tumor
      1 = Glioma
      2 = Meningioma
      3 = Pituitary Tumor

    Steps:
      1. Preprocess RGB image to 256x256 tensor with ImageNet normalization.
      2. Forward pass through U-Net -> Softmax probabilities over 4 classes.
      3. Argmax over class dimension -> Discrete class mask {0, 1, 2, 3}.
      4. Resize class mask to original dimensions using nearest-neighbor interpolation.
      5. Calculate per-class pixel counts, percentages, and dominant tumor subtype.
      6. Generate vibrant 4-class segmentation mask:
         - Background: Transparent/Dark
         - Glioma: #EF4444 (Coral Red)
         - Meningioma: #F59E0B (Amber)
         - Pituitary: #10B981 (Emerald)
      7. Generate 40% opacity overlay with class-specific boundary contours.
      8. Return spatial metrics without synthetic mm² for image uploads.
    """
    model = get_mri_segmentation_model()
    if model is None:
        raise RuntimeError("MRI 4-Class Segmentation model (ResNet34 U-Net) is not loaded or configured.")

    start_time = time.perf_counter()

    # 1. Preprocessing (RGB -> 256x256 -> ImageNet Normalized Tensor)
    tensor, original_rgb = preprocess_mri_segmentation(image_input, target_size=Config.MRI_SEG_INPUT_SIZE)
    orig_h, orig_w = original_rgb.shape[:2]

    # 2. Forward Pass -> Softmax -> Argmax
    device = Config.DEVICE
    with torch.no_grad():
        logits = model(tensor.to(device))  # Shape: (1, 4, 256, 256)
        probs_tensor = torch.softmax(logits, dim=1)  # Shape: (1, 4, 256, 256)
        pred_mask_256 = torch.argmax(probs_tensor, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)  # Shape: (256, 256)
        probs_256 = probs_tensor.squeeze(0).cpu().numpy()  # Shape: (4, 256, 256)

    inference_time = time.perf_counter() - start_time

    # 3. Nearest-Neighbor Resizing to Original Scan Dimensions
    # Using INTER_NEAREST strictly guarantees masks contain only class IDs {0, 1, 2, 3}
    pred_mask = cv2.resize(pred_mask_256, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    pred_mask = np.clip(pred_mask, 0, 3).astype(np.uint8)

    # 4. Per-Class Quantitative Metrics & Subtype Determination
    total_pixels = int(orig_h * orig_w)
    c1_pixels = int(np.sum(pred_mask == 1))  # Glioma
    c2_pixels = int(np.sum(pred_mask == 2))  # Meningioma
    c3_pixels = int(np.sum(pred_mask == 3))  # Pituitary Tumor
    tumor_pixels = c1_pixels + c2_pixels + c3_pixels
    tumor_area_pct = round(float((tumor_pixels / total_pixels) * 100.0), 2)
    tumor_detected = bool(tumor_pixels > 30)

    class_counts = {1: c1_pixels, 2: c2_pixels, 3: c3_pixels}
    class_names = {
        0: "No Tumor",
        1: "Glioma",
        2: "Meningioma",
        3: "Pituitary Tumor"
    }

    if tumor_detected:
        dominant_cls = max(class_counts, key=class_counts.get)
        dominant_label = class_names[dominant_cls]
        prediction = dominant_label
        # Confidence: average softmax probability of the dominant class in its segmented region
        mask_dominant_256 = (pred_mask_256 == dominant_cls)
        if np.any(mask_dominant_256):
            conf_val = float(np.mean(probs_256[dominant_cls, mask_dominant_256])) * 100.0
        else:
            conf_val = 85.0
    else:
        dominant_cls = 0
        dominant_label = "No Tumor"
        prediction = "No Tumor Detected"
        # Confidence: average softmax probability of background class
        conf_val = float(np.mean(probs_256[0, :])) * 100.0

    confidence = round(max(50.0, min(99.9, conf_val)), 2)

    # Per-Class Distribution
    class_distribution = {
        "glioma": {
            "class_id": 1,
            "label": "Glioma",
            "color": "#EF4444",
            "pixel_count": c1_pixels,
            "percentage": round(float((c1_pixels / total_pixels) * 100.0), 2)
        },
        "meningioma": {
            "class_id": 2,
            "label": "Meningioma",
            "color": "#F59E0B",
            "pixel_count": c2_pixels,
            "percentage": round(float((c2_pixels / total_pixels) * 100.0), 2)
        },
        "pituitary": {
            "class_id": 3,
            "label": "Pituitary Tumor",
            "color": "#10B981",
            "pixel_count": c3_pixels,
            "percentage": round(float((c3_pixels / total_pixels) * 100.0), 2)
        },
        "background": {
            "class_id": 0,
            "label": "Background / No Tumor",
            "color": "#0F172A",
            "pixel_count": int(np.sum(pred_mask == 0)),
            "percentage": round(float((np.sum(pred_mask == 0) / total_pixels) * 100.0), 2)
        }
    }

    # 5. Visual Artifact Generation
    out_dir = os.path.join(Config.GENERATED_FOLDER, analysis_id)
    os.makedirs(out_dir, exist_ok=True)

    # A) Original MRI Scan
    original_save_path = os.path.join(out_dir, "original_mri.png")
    Image.fromarray(original_rgb).save(original_save_path)
    original_url = f"/static/generated/{analysis_id}/original_mri.png"

    # B) 4-Class Color-Coded Segmentation Mask
    # Glioma = #EF4444 (239, 68, 68), Meningioma = #F59E0B (245, 158, 11), Pituitary = #10B981 (16, 185, 129)
    mask_visual = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    mask_visual[pred_mask == 1] = [239, 68, 68]   # Coral Red
    mask_visual[pred_mask == 2] = [245, 158, 11]  # Amber
    mask_visual[pred_mask == 3] = [16, 185, 129]  # Emerald

    mask_save_path = os.path.join(out_dir, "tumor_mask.png")
    Image.fromarray(mask_visual).save(mask_save_path)
    mask_url = f"/static/generated/{analysis_id}/tumor_mask.png"

    # C) Multi-Class High-Visibility Overlay:
    # Blend original image with 40% opacity color tint + 2px class-specific boundary contours
    overlay_rgb = original_rgb.copy()
    color_map = {
        1: (239, 68, 68),   # Glioma: #EF4444
        2: (245, 158, 11),  # Meningioma: #F59E0B
        3: (16, 185, 129)   # Pituitary: #10B981
    }
    alpha = 0.40

    if tumor_detected:
        for cls_id, color in color_map.items():
            cls_mask = (pred_mask == cls_id)
            if np.any(cls_mask):
                # 40% alpha blend on tumor pixels of this class
                overlay_rgb[cls_mask] = (
                    (1.0 - alpha) * original_rgb[cls_mask] + alpha * np.array(color, dtype=np.uint8)
                ).astype(np.uint8)

                # Class-specific boundary contours (2px thickness)
                cls_mask_uint8 = cls_mask.astype(np.uint8)
                contours, _ = cv2.findContours(cls_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay_rgb, contours, -1, color, 2)

    overlay_save_path = os.path.join(out_dir, "segmentation_overlay.png")
    Image.fromarray(overlay_rgb).save(overlay_save_path)
    overlay_url = f"/static/generated/{analysis_id}/segmentation_overlay.png"

    seg_metrics = Config.MRI_SEG_METRICS
    spatial_metrics = {
        "tumor_detected": tumor_detected,
        "dominant_tumor_type": dominant_label,
        "tumor_pixels": tumor_pixels,
        "total_pixels": total_pixels,
        "tumor_area_percentage": tumor_area_pct,
        "estimated_area_mm2": None,  # Pixel-spacing metadata not available for standard uploads
        "class_distribution": class_distribution,
        "reported_accuracy": seg_metrics["test_performance"]["accuracy"],
        "reported_precision": seg_metrics["test_performance"]["precision"],
        "reported_recall": seg_metrics["test_performance"]["recall"],
        "reported_f1": seg_metrics["test_performance"]["f1_score"],
        "reported_loss": seg_metrics["test_performance"]["test_loss"],
        "evaluation_note": seg_metrics.get("evaluation_note", "Test performance against synthetic/pseudo segmentation masks")
    }

    return {
        "success": True,
        "modality": "MRI",
        "task_type": "segmentation",
        "analysis_id": analysis_id,
        "prediction": prediction,
        "dominant_class": dominant_label,
        "confidence": confidence,
        "inference_time": round(inference_time, 4),
        "model_name": seg_metrics["model_name"],
        "original_url": original_url,
        "mask_url": mask_url,
        "overlay_url": overlay_url,
        "spatial_metrics": spatial_metrics,
        "test_dataset_performance": seg_metrics["test_performance"]
    }
