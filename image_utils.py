import os
import cv2
import numpy as np
from PIL import Image

def enhance_medical_contrast(image_np: np.ndarray) -> np.ndarray:
    """Enhance grayscale contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    if len(image_np.shape) == 3 and image_np.shape[2] == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_np.copy()
        
    # Ensure uint8 [0, 255]
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

def create_segmentation_overlay(
    original_img: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
    contour_thickness: int = 2,
    color_rgb: tuple = (0, 212, 255),  # Medical Cyan / Neon Teal
    contour_color_rgb: tuple = (255, 60, 60)  # Bright Red Contour
) -> np.ndarray:
    """
    Create a clean, publication-grade segmentation overlay on top of original medical scan.
    - original_img: (H, W, 3) or (H, W) in uint8 or float [0, 1] / [0, 255]
    - binary_mask: (H, W) binary array where tumor = 1 / 255
    """
    # Normalize original image to RGB uint8
    if original_img.dtype != np.uint8:
        if original_img.max() <= 1.0:
            base = (original_img * 255).astype(np.uint8)
        else:
            base = cv2.normalize(original_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        base = original_img.copy()

    if len(base.shape) == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    elif base.shape[2] == 1:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)

    H, W = base.shape[:2]
    
    # Resize mask to base dimensions if needed
    if binary_mask.shape[:2] != (H, W):
        mask_resized = cv2.resize(binary_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    else:
        mask_resized = binary_mask.astype(np.uint8)

    mask_bool = mask_resized > 0

    overlay = base.copy()
    if np.any(mask_bool):
        # Create solid color layer
        color_layer = np.zeros_like(base, dtype=np.uint8)
        color_layer[mask_bool] = color_rgb  # [R, G, B]
        
        # Blend tumor region
        blended = cv2.addWeighted(base, 1.0 - alpha, color_layer, alpha, 0)
        overlay[mask_bool] = blended[mask_bool]

        # Draw smooth boundary contours
        contours, _ = cv2.findContours(
            (mask_resized > 0).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, contour_color_rgb, contour_thickness, lineType=cv2.LINE_AA)

    return overlay

def create_pet_heatmap_overlay(
    pet_slice: np.ndarray,
    mask_slice: np.ndarray = None,
    alpha: float = 0.5,
    colormap=cv2.COLORMAP_TURBO
) -> np.ndarray:
    """Generate high-contrast colorized PET slice with optional segmentation boundary."""
    # Normalize PET slice to 0-255
    if pet_slice.max() > pet_slice.min():
        norm = ((pet_slice - pet_slice.min()) / (pet_slice.max() - pet_slice.min()) * 255.0).astype(np.uint8)
    else:
        norm = np.zeros(pet_slice.shape, dtype=np.uint8)

    # Colorize with turbo or hot colormap
    colorized = cv2.applyColorMap(norm, colormap)
    colorized_rgb = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)

    if mask_slice is not None and np.any(mask_slice > 0):
        # Add highlighted contour
        mask_uint8 = (mask_slice > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(colorized_rgb, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        
    return colorized_rgb

def save_mask_image(mask_np: np.ndarray, save_path: str):
    """Save binary mask as clean black & white PNG."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    mask_uint8 = ((mask_np > 0) * 255).astype(np.uint8)
    Image.fromarray(mask_uint8).save(save_path)

def save_overlay_image(overlay_np: np.ndarray, save_path: str):
    """Save overlay visualization as PNG."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if overlay_np.dtype != np.uint8:
        overlay_np = (overlay_np * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(overlay_np).save(save_path)

def compute_mask_metrics(binary_mask: np.ndarray, total_image_pixels: int = None) -> dict:
    """Compute spatial statistics of segmented lesion."""
    tumor_pixels = int(np.sum(binary_mask > 0))
    total_pixels = total_image_pixels or binary_mask.size
    tumor_ratio = (tumor_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

    metrics = {
        "tumor_detected": tumor_pixels > 20,  # Minimum pixel threshold to avoid noise
        "tumor_pixel_count": tumor_pixels,
        "total_pixel_count": total_pixels,
        "tumor_area_percentage": round(tumor_ratio, 3)
    }

    if tumor_pixels > 0:
        y_indices, x_indices = np.where(binary_mask > 0)
        metrics["bounding_box"] = {
            "min_x": int(np.min(x_indices)),
            "max_x": int(np.max(x_indices)),
            "min_y": int(np.min(y_indices)),
            "max_y": int(np.max(y_indices)),
            "width": int(np.max(x_indices) - np.min(x_indices) + 1),
            "height": int(np.max(y_indices) - np.min(y_indices) + 1)
        }
        metrics["centroid"] = {
            "x": round(float(np.mean(x_indices)), 1),
            "y": round(float(np.mean(y_indices)), 1)
        }
    else:
        metrics["bounding_box"] = None
        metrics["centroid"] = None

    return metrics

def calculate_ground_truth_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Calculate validation metrics if ground-truth mask is provided."""
    pred = (pred_mask > 0).astype(bool)
    gt = (gt_mask > 0).astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    pred_sum = pred.sum()
    gt_sum = gt.sum()

    dice = (2.0 * intersection) / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    iou = intersection / union if union > 0 else 1.0
    precision = intersection / pred_sum if pred_sum > 0 else 1.0
    recall = intersection / gt_sum if gt_sum > 0 else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "dice": round(float(dice) * 100, 2),
        "iou": round(float(iou) * 100, 2),
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1_score": round(float(f1) * 100, 2)
    }
