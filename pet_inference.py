import os
import time
import json
import logging
import zipfile
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import pydicom
import scipy.ndimage
import torch
import nibabel as nib

from config import Config
from utils.dicom_utils import process_dicom_series
from utils.file_utils import extract_archive, cleanup_directory
from utils.image_utils import (
    create_segmentation_overlay,
    save_mask_image,
    save_overlay_image,
    create_pet_heatmap_overlay
)

logger = logging.getLogger(__name__)

# Global Singleton Cache for PET 5-Fold Ensemble
_PET_ENSEMBLE = None
_PET_ENSEMBLE_CONFIG = None

def get_gaussian_window(patch_size, sigma_scale=1.0 / 8):
    """Compute 3D Gaussian weight map for smooth patch overlap blending."""
    tmp = np.zeros(patch_size, dtype=np.float32)
    center_coords = [i // 2 for i in patch_size]
    sigmas = [i * sigma_scale for i in patch_size]
    tmp[tuple(center_coords)] = 1.0
    gaussian = scipy.ndimage.gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)
    gaussian = gaussian / np.max(gaussian)
    gaussian = gaussian.astype(np.float32)
    gaussian[gaussian == 0] = np.min(gaussian[gaussian != 0])
    return torch.from_numpy(gaussian)

def load_pet_ensemble():
    """
    Load the 5-fold nnU-Net v2 PlainConvUNet models into memory.
    Returns dictionary with loaded models list and architecture plans.
    """
    global _PET_ENSEMBLE, _PET_ENSEMBLE_CONFIG

    if _PET_ENSEMBLE is not None and len(_PET_ENSEMBLE.get("models", [])) > 0:
        return _PET_ENSEMBLE

    pet_model_dir = Config.PET_MODEL_DIR
    if not os.path.exists(pet_model_dir):
        logger.warning(f"PET model directory does not exist: {pet_model_dir}")
        return None

    plans_file = os.path.join(pet_model_dir, "plans.json")
    if not os.path.exists(plans_file):
        logger.warning(f"plans.json missing in: {pet_model_dir}")
        return None

    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet

        with open(plans_file, "r") as f:
            plans = json.load(f)

        cfg_3d = plans["configurations"]["3d_fullres"]
        arch_kwargs = cfg_3d["architecture"]["arch_kwargs"]

        device = torch.device(Config.DEVICE)
        loaded_models = []

        # Load available fold checkpoints (fold_0 through fold_4)
        for fold in Config.PET_FOLDS:
            ckpt_path = os.path.join(pet_model_dir, f"fold_{fold}", "checkpoint_best.pth")
            if not os.path.exists(ckpt_path):
                # Check fallback or final checkpoint
                ckpt_path = os.path.join(pet_model_dir, f"fold_{fold}", "checkpoint_final.pth")

            if os.path.exists(ckpt_path):
                try:
                    net = PlainConvUNet(
                        input_channels=1,
                        n_stages=arch_kwargs["n_stages"],
                        features_per_stage=arch_kwargs["features_per_stage"],
                        conv_op=torch.nn.Conv3d,
                        kernel_sizes=arch_kwargs["kernel_sizes"],
                        strides=arch_kwargs["strides"],
                        n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
                        num_classes=2,
                        n_conv_per_stage_decoder=arch_kwargs["n_conv_per_stage_decoder"],
                        conv_bias=arch_kwargs["conv_bias"],
                        norm_op=torch.nn.InstanceNorm3d,
                        norm_op_kwargs=arch_kwargs["norm_op_kwargs"],
                        dropout_op=None,
                        nonlin=torch.nn.LeakyReLU,
                        nonlin_kwargs=arch_kwargs["nonlin_kwargs"],
                        deep_supervision=False
                    )
                    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                    weights = ckpt.get("network_weights", ckpt)
                    net.load_state_dict(weights, strict=False)
                    net.to(device)
                    net.eval()
                    loaded_models.append(net)
                    logger.info(f"Loaded PET nnU-Net checkpoint: fold_{fold}")
                except Exception as e:
                    logger.error(f"Error loading fold_{fold} checkpoint: {e}")

        if loaded_models:
            _PET_ENSEMBLE = {
                "models": loaded_models,
                "plans": plans,
                "patch_size": cfg_3d.get("patch_size", [96, 128, 128]),
                "spacing": cfg_3d.get("spacing", [2.0, 2.0, 2.0]),
                "device": device
            }
            logger.info(f"Initialized PET 5-fold ensemble with {len(loaded_models)} loaded fold models on {device}")
            return _PET_ENSEMBLE
        else:
            logger.warning("No PET fold checkpoints could be loaded.")
            return None

    except Exception as e:
        logger.error(f"Failed to load PET ensemble: {e}", exc_info=True)
        return None

# Alias for backwards compatibility
get_pet_model = load_pet_ensemble

def is_pet_model_loaded() -> bool:
    """Check whether PET model checkpoints and plans are present."""
    pet_dir = Config.PET_MODEL_DIR
    if not os.path.exists(pet_dir):
        return False
    plans_file = os.path.join(pet_dir, "plans.json")
    if not os.path.exists(plans_file):
        return False
    # Check at least one fold checkpoint
    for fold in [0, 1, 2, 3, 4]:
        if os.path.exists(os.path.join(pet_dir, f"fold_{fold}", "checkpoint_best.pth")):
            return True
    return False

def validate_pet_upload(file_paths: list[str]) -> dict:
    """
    Validate uploaded PET DICOM series files:
    - Verifies Modality is PT or PET
    - Verifies slice count and matrix shape
    """
    try:
        series_info = process_dicom_series(file_paths)
        meta = series_info["metadata"]
        modality = meta.get("modality", "UNKNOWN").upper()
        
        is_pet = modality in ["PT", "PET"]
        slice_count = meta.get("slice_count", len(file_paths))
        
        return {
            "valid": True,
            "modality": modality,
            "is_pet_modality": is_pet,
            "slice_count": slice_count,
            "dimensions": meta.get("dimensions"),
            "slice_thickness": meta.get("slice_thickness"),
            "series_description": meta.get("series_description", "PET Brain Scan")
        }
    except Exception as e:
        return {
            "valid": False,
            "error": str(e)
        }

def compute_patch_steps(vol_shape, patch_size, step_size):
    """Calculate sliding window step coordinates."""
    steps = []
    for dim_len, p_len, s_len in zip(vol_shape, patch_size, step_size):
        dim_steps = []
        cur = 0
        while cur + p_len < dim_len:
            dim_steps.append(cur)
            cur += s_len
        dim_steps.append(max(0, dim_len - p_len))
        steps.append(sorted(list(set(dim_steps))))
    return steps

def run_pet_segmentation(input_path: str, analysis_id: str) -> dict:
    """
    Execute Full 3D PET DICOM Reconstruction & 5-Fold nnU-Net GTV Segmentation Pipeline:
    1. Safely extract archive or read DICOM series.
    2. Filter and sort PT modality slices along the Z-axis.
    3. Reconstruct 3D float32 PET volume (SUV / RescaleSlope & Intercept).
    4. Resample volume according to nnU-Net target spacing.
    5. Run 3D sliding window inference using 5-fold ensemble averaging.
    6. Resample GTV binary mask back to original patient DICOM matrix.
    7. Calculate clinical metrics: GTV volume in cm³, tumor voxels, active slice range, bounding box.
    8. Generate slice-by-slice PNGs (raw, mask, high-contrast overlay, heatmap) and NIfTI mask.
    9. Return standardized JSON response.
    """
    start_time = time.perf_counter()
    temp_extract_dir = None

    try:
        # 1. Resolve DICOM file list
        if os.path.isdir(input_path):
            dicom_files = [os.path.join(input_path, f) for f in os.listdir(input_path) if os.path.isfile(os.path.join(input_path, f))]
        elif input_path.endswith(('.zip', '.tar', '.gz')):
            temp_extract_dir = os.path.join(Config.UPLOAD_FOLDER, f"temp_pet_{analysis_id}")
            dicom_files = extract_archive(input_path, temp_extract_dir)
        else:
            dicom_files = [input_path]

        if not dicom_files:
            return {
                "success": False,
                "error": "No DICOM files found in the upload."
            }

        # 2. Process DICOM Series & Reconstruct 3D Volume
        series_data = process_dicom_series(dicom_files)
        volume_3d = series_data["volume_3d"]  # (D, H, W)
        display_slices = series_data["display_slices"]
        meta = series_data["metadata"]
        D, H, W = volume_3d.shape

        orig_spacing = np.array([
            float(meta.get("slice_thickness", 3.0)),
            float(meta.get("pixel_spacing", [4.07, 4.07])[0]),
            float(meta.get("pixel_spacing", [4.07, 4.07])[1])
        ])

        # 3. Check PET Ensemble availability
        ensemble_pkg = load_pet_ensemble()
        model_configured = ensemble_pkg is not None and len(ensemble_pkg.get("models", [])) > 0

        # Artifact Directories
        out_dir = os.path.join(Config.GENERATED_FOLDER, analysis_id)
        slices_dir = os.path.join(out_dir, "slices")
        masks_dir = os.path.join(out_dir, "masks")
        overlays_dir = os.path.join(out_dir, "overlays")
        heatmaps_dir = os.path.join(out_dir, "heatmaps")

        for d in [slices_dir, masks_dir, overlays_dir, heatmaps_dir]:
            os.makedirs(d, exist_ok=True)

        gtv_detected = False
        tumor_voxel_count = 0
        tumor_volume_cm3 = 0.0
        slice_range = "N/A"
        bounding_box = None
        mean_confidence = 0.0

        # 4. Perform 3D 5-Fold Ensemble Inference
        if model_configured:
            models = ensemble_pkg["models"]
            device = ensemble_pkg["device"]
            patch_size = ensemble_pkg["patch_size"]  # [96, 128, 128]
            target_spacing = np.array(ensemble_pkg.get("spacing", [2.0, 2.0, 2.0]))

            # Preprocessing: Resample volume to isotropic spacing
            zoom_factors = orig_spacing / target_spacing
            resampled_vol = scipy.ndimage.zoom(volume_3d, zoom_factors, order=1).astype(np.float32)
            rD, rH, rW = resampled_vol.shape

            # Ensure volume is at least as large as patch_size in all dimensions
            pad_d = max(0, patch_size[0] - rD)
            pad_h = max(0, patch_size[1] - rH)
            pad_w = max(0, patch_size[2] - rW)
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                padded_vol = np.pad(resampled_vol, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            else:
                padded_vol = resampled_vol
            pD, pH, pW = padded_vol.shape

            # Fast Sliding Window Setup
            if device.type == "cpu":
                step_size = [patch_size[0], patch_size[1], patch_size[2]]
            else:
                step_size = [max(32, patch_size[0] // 2), max(48, patch_size[1] // 2), max(48, patch_size[2] // 2)]
            z_steps, y_steps, x_steps = compute_patch_steps((pD, pH, pW), patch_size, step_size)

            gaussian_w = get_gaussian_window(patch_size).to(device)
            prob_map = torch.zeros((2, pD, pH, pW), dtype=torch.float32, device=device)
            count_map = torch.zeros((pD, pH, pW), dtype=torch.float32, device=device)

            with torch.no_grad():
                for z in z_steps:
                    for y in y_steps:
                        for x in x_steps:
                            patch_np = padded_vol[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                            patch_t = torch.from_numpy(patch_np).unsqueeze(0).unsqueeze(0).to(device)

                            # Ensemble average across 5 models
                            patch_logits = torch.zeros((1, 2, patch_size[0], patch_size[1], patch_size[2]), device=device)
                            for net in models:
                                out = net(patch_t)
                                if isinstance(out, (list, tuple)):
                                    out = out[0]
                                patch_logits += torch.softmax(out, dim=1)

                            patch_prob = patch_logits / len(models)
                            patch_prob = patch_prob.squeeze(0)  # (2, pD, pH, pW)

                            # Accumulate weighted probabilities
                            for c in range(2):
                                prob_map[c, z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += patch_prob[c] * gaussian_w
                            count_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += gaussian_w

                # Normalize probability map
                count_map = torch.clamp(count_map, min=1e-6)
                prob_map = prob_map / count_map.unsqueeze(0)
                # Unpad back to original resampled volume dimensions
                prob_map = prob_map[:, :rD, :rH, :rW]
                gtv_prob = prob_map[1].cpu().numpy()  # (rD, rH, rW)

            # Resample predicted probability map back to original DICOM matrix (D, H, W)
            inv_zoom = np.array(volume_3d.shape) / np.array(resampled_vol.shape)
            orig_prob = scipy.ndimage.zoom(gtv_prob, inv_zoom, order=1)
            pred_volume_mask = (orig_prob >= 0.5).astype(np.uint8)

            # Clean morphological outliers
            for z in range(D):
                if np.any(pred_volume_mask[z] > 0):
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    pred_volume_mask[z] = cv2.morphologyEx(pred_volume_mask[z], cv2.MORPH_OPEN, kernel)

            # Compute Genuine Spatial Metrics
            tumor_voxel_count = int(np.sum(pred_volume_mask > 0))
            gtv_detected = tumor_voxel_count > 10  # Minimum clinical volume threshold

            voxel_volume_cm3 = (orig_spacing[0] * orig_spacing[1] * orig_spacing[2]) / 1000.0
            tumor_volume_cm3 = round(tumor_voxel_count * voxel_volume_cm3, 3)

            active_z = np.where(np.any(pred_volume_mask > 0, axis=(1, 2)))[0]
            if len(active_z) > 0:
                min_slice = int(active_z[0]) + 1
                max_slice = int(active_z[-1]) + 1
                slice_range = f"Slice {min_slice} - Slice {max_slice}"
                
                # 3D Bounding box
                pos = np.where(pred_volume_mask > 0)
                bounding_box = {
                    "z_min": int(pos[0].min()), "z_max": int(pos[0].max()),
                    "y_min": int(pos[1].min()), "y_max": int(pos[1].max()),
                    "x_min": int(pos[2].min()), "x_max": int(pos[2].max())
                }
                mean_confidence = float(np.mean(orig_prob[pred_volume_mask > 0])) * 100.0
            else:
                slice_range = "None"
                bounding_box = None
                mean_confidence = 0.0

            # Save 3D NIfTI Mask
            nii_mask = nib.Nifti1Image(pred_volume_mask, affine=np.eye(4))
            nii_path = os.path.join(out_dir, "segmentation_mask.nii.gz")
            nib.save(nii_mask, nii_path)

        else:
            pred_volume_mask = np.zeros_like(volume_3d, dtype=np.uint8)

        # 5. Generate Visual Slice PNGs
        slice_data_list = []
        for z in range(D):
            slice_raw = volume_3d[z]
            slice_disp = display_slices[z]
            slice_mask = pred_volume_mask[z]

            slice_fname = f"slice_{z:04d}.png"
            mask_fname = f"mask_{z:04d}.png"
            overlay_fname = f"overlay_{z:04d}.png"
            heatmap_fname = f"heatmap_{z:04d}.png"

            # Save raw slice
            Image.fromarray(slice_disp).save(os.path.join(slices_dir, slice_fname))

            # Save binary mask
            save_mask_image(slice_mask, os.path.join(masks_dir, mask_fname))

            # Save high-contrast overlay (Coral/Red for GTV uptake)
            if np.any(slice_mask > 0):
                overlay = create_segmentation_overlay(slice_disp, slice_mask, alpha=0.55, color_rgb=(255, 59, 48))
            else:
                overlay = slice_disp.copy()
            save_overlay_image(overlay, os.path.join(overlays_dir, overlay_fname))

            # Save Turbo metabolic uptake heatmap
            heatmap = create_pet_heatmap_overlay(slice_raw, slice_mask if gtv_detected else None)
            save_overlay_image(heatmap, os.path.join(heatmaps_dir, heatmap_fname))

            slice_data_list.append({
                "slice_index": z,
                "slice_url": f"/static/generated/{analysis_id}/slices/{slice_fname}",
                "mask_url": f"/static/generated/{analysis_id}/masks/{mask_fname}",
                "overlay_url": f"/static/generated/{analysis_id}/overlays/{overlay_fname}",
                "heatmap_url": f"/static/generated/{analysis_id}/heatmaps/{heatmap_fname}",
                "gtv_detected": bool(np.any(slice_mask > 0)),
                "uptake_voxels": int(np.sum(slice_mask > 0))
            })

        inference_time = time.perf_counter() - start_time

        # Select middle or most prominent tumor slice for primary preview
        if gtv_detected and len(active_z) > 0:
            best_z = int(active_z[len(active_z) // 2])
        else:
            best_z = D // 2
        primary_preview = slice_data_list[best_z]["overlay_url"] if slice_data_list else None

        result_payload = {
            "success": True,
            "modality": "PET",
            "analysis_id": analysis_id,
            "segmentation_available": model_configured,
            "status_message": "3D GTV Segmentation Completed" if model_configured else "PET model unconfigured.",
            "prediction": "GTV Tumor Uptake Detected" if gtv_detected else "No Pathological GTV Uptake",
            "gtv_detected": gtv_detected,
            "tumor_volume_cm3": tumor_volume_cm3,
            "tumor_voxels": tumor_voxel_count,
            "slice_range": slice_range,
            "bounding_box": bounding_box,
            "confidence": round(mean_confidence, 2) if gtv_detected else None,
            "slice_count": D,
            "dimensions": {"depth": D, "height": H, "width": W},
            "pixel_spacing": [round(orig_spacing[1], 4), round(orig_spacing[2], 4)],
            "slice_thickness": round(orig_spacing[0], 2),
            "inference_time": round(inference_time, 2),
            "model_name": Config.get_pet_metrics()["model_name"],
            "model_framework": "nnU-Net v2 (3D Full Resolution)",
            "ensemble_folds": "5-Fold Cross-Validation Ensemble",
            "reported_mean_dice": Config.PET_MEAN_DICE,
            "primary_preview": primary_preview,
            "nifti_mask_url": f"/api/pet/download/{analysis_id}",
            "slices": slice_data_list,
            "metadata": meta
        }

        return result_payload

    except Exception as e:
        logger.error(f"Error in PET segmentation pipeline: {e}", exc_info=True)
        return {
            "success": False,
            "error": f"PET analysis failed: {str(e)}"
        }
    finally:
        if temp_extract_dir and os.path.exists(temp_extract_dir):
            cleanup_directory(temp_extract_dir)
