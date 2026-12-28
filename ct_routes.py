import os
import logging
from flask import request

from . import ct_bp
from config import Config
from inference.ct_inference import run_ct_classification, is_ct_model_loaded
from database.database import save_analysis
from utils.file_utils import generate_analysis_id, allowed_file, save_uploaded_file
from utils.response_utils import api_success, api_error

logger = logging.getLogger(__name__)

@ct_bp.route("/api/ct/analyze", methods=["POST"])
def analyze_ct():
    """
    POST /api/ct/analyze
    Analyzes an uploaded CT brain scan (JPG, PNG, or DICOM) for tumor classification.
    """
    if "image" not in request.files:
        return api_error("No image or DICOM file provided in the request.", "MISSING_FILE", 400)

    image_file = request.files["image"]
    if not image_file or not image_file.filename:
        return api_error("Empty file submitted.", "EMPTY_FILE", 400)

    allowed_ct_exts = Config.ALLOWED_IMAGE_EXTENSIONS | Config.ALLOWED_DICOM_EXTENSIONS
    if not allowed_file(image_file.filename, allowed_ct_exts):
        return api_error(
            "Unsupported file format. Please upload JPG, PNG, or DICOM (.dcm).",
            "INVALID_EXTENSION", 400
        )

    if not is_ct_model_loaded():
        return api_error(
            "CT Classification model is not currently loaded on the server.",
            "MODEL_UNAVAILABLE", 503
        )

    analysis_id = generate_analysis_id("CT")

    try:
        # Save uploaded CT file safely
        saved_file_path, original_filename = save_uploaded_file(image_file, subfolder="ct")

        # Execute Classification Pipeline
        result = run_ct_classification(
            file_path=saved_file_path,
            analysis_id=analysis_id
        )

        # Commit to SQLite Database
        from flask import session
        db_record = save_analysis(
            analysis_id=analysis_id,
            modality="CT",
            filename=original_filename,
            prediction=result["prediction"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            inference_time=result["inference_time"],
            model_name=Config.CT_METRICS["model_name"],
            result_path=result["preview_url"],
            metadata=result.get("metadata"),
            user_id=session.get("user_id"),
            username=session.get("username", "demo_doctor")
        )

        result["id"] = db_record.id
        return api_success(result, message="CT brain tumor classification completed successfully.")

    except Exception as e:
        logger.error(f"CT Analysis failed for {image_file.filename}: {e}", exc_info=True)
        return api_error(
            "An error occurred while classifying CT brain scan.",
            "INFERENCE_ERROR", 500,
            details={"message": str(e)}
        )
