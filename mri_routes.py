import os
import logging
from flask import request, session

from . import mri_bp
from config import Config
from inference.mri_inference import (
    run_mri_classification,
    is_mri_model_loaded,
    get_mri_model,
    run_mri_segmentation,
    is_mri_segmentation_model_loaded,
    get_mri_segmentation_model
)
from database.database import save_analysis
from utils.file_utils import generate_analysis_id, allowed_file, save_uploaded_file
from utils.response_utils import api_success, api_error

logger = logging.getLogger(__name__)

@mri_bp.route("/api/mri/analyze", methods=["POST"])
def analyze_mri():
    """
    POST /api/mri/analyze
    Analyzes an uploaded MRI brain scan.
    Supports two clean analysis modes via 'task_type' (or 'analysis_type'):
    1. 'classification': 4-class classification (Glioma, Meningioma, No Tumor, Pituitary) + Grad-CAM heatmap.
    2. 'segmentation': Pixel-level tumor boundary localization (4-Class ResNet-34 U-Net) + binary mask + overlay + area metrics.
    """
    if "image" not in request.files:
        return api_error("No image file provided in the request.", "MISSING_FILE", 400)

    image_file = request.files["image"]
    if not image_file or not image_file.filename:
        return api_error("Empty file submitted.", "EMPTY_FILE", 400)

    if not allowed_file(image_file.filename, Config.ALLOWED_IMAGE_EXTENSIONS):
        return api_error(
            "Unsupported file format. Please upload JPG, JPEG, or PNG.",
            "INVALID_EXTENSION", 400
        )

    task_type = request.form.get("task_type", request.form.get("analysis_type", "classification")).lower().strip()
    if task_type not in ["classification", "segmentation"]:
        task_type = "classification"

    analysis_id = generate_analysis_id("MRI")

    try:
        saved_img_path, original_filename = save_uploaded_file(image_file, subfolder="mri")

        if task_type == "segmentation":
            # 1. Segmentation Pipeline (4-Class ResNet-34 U-Net)
            if not is_mri_segmentation_model_loaded():
                get_mri_segmentation_model()
            if not is_mri_segmentation_model_loaded():
                return api_error(
                    "MRI Segmentation model (4-Class ResNet-34 U-Net) is not available on the server.",
                    "MODEL_UNAVAILABLE", 503
                )

            result = run_mri_segmentation(
                image_input=saved_img_path,
                analysis_id=analysis_id
            )

            db_record = save_analysis(
                analysis_id=analysis_id,
                modality="MRI",
                filename=original_filename,
                prediction=result["prediction"],
                confidence=result.get("confidence"),
                inference_time=result["inference_time"],
                model_name=Config.MRI_SEG_METRICS["model_name"],
                result_path=result["original_url"],
                mask_path=result.get("mask_url"),
                overlay_path=result.get("overlay_url"),
                metadata={
                    "task_type": "segmentation",
                    "spatial_metrics": result.get("spatial_metrics")
                },
                user_id=session.get("user_id"),
                username=session.get("username", "demo_doctor")
            )

            result["id"] = db_record.id
            return api_success(result, message="MRI brain tumor boundary segmentation completed successfully.")

        else:
            # 2. Classification Pipeline (EfficientNet-B0 4-Class + Grad-CAM)
            if not is_mri_model_loaded():
                get_mri_model()
            if not is_mri_model_loaded():
                return api_error(
                    "MRI Classification model is not currently loaded on the server.",
                    "MODEL_UNAVAILABLE", 503
                )

            result = run_mri_classification(
                image_input=saved_img_path,
                analysis_id=analysis_id
            )

            db_record = save_analysis(
                analysis_id=analysis_id,
                modality="MRI",
                filename=original_filename,
                prediction=result["prediction"],
                confidence=result.get("confidence"),
                probabilities=result.get("probabilities"),
                inference_time=result["inference_time"],
                model_name=Config.MRI_METRICS["model_name"],
                result_path=result["original_url"],
                overlay_path=result.get("overlay_url"),
                metadata={"task_type": "classification"},
                user_id=session.get("user_id"),
                username=session.get("username", "demo_doctor")
            )

            result["id"] = db_record.id
            return api_success(result, message="MRI brain tumor classification completed successfully.")

    except Exception as e:
        logger.error(f"MRI Analysis failed for {image_file.filename} (mode={task_type}): {e}", exc_info=True)
        return api_error(
            f"An error occurred while running MRI tumor {task_type}.",
            "INFERENCE_ERROR", 500,
            details={"message": str(e)}
        )
