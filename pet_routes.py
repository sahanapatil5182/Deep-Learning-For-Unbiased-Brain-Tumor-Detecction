import os
import io
import json
import logging
import zipfile
from flask import request, send_file, jsonify, session

from . import pet_bp
from config import Config
from inference.pet_inference import (
    run_pet_segmentation,
    validate_pet_upload,
    is_pet_model_loaded
)
from database.database import save_analysis, get_analysis_by_id
from utils.file_utils import (
    generate_analysis_id,
    allowed_file,
    save_uploaded_file,
    extract_archive,
    cleanup_directory
)
from utils.response_utils import api_success, api_error

logger = logging.getLogger(__name__)

@pet_bp.route("/api/pet/validate", methods=["POST"])
@pet_bp.route("/api/pet/upload", methods=["POST"])
def validate_pet():
    """
    POST /api/pet/validate & POST /api/pet/upload
    Pre-validates uploaded PET DICOM series or ZIP archive.
    """
    if "file" not in request.files and "files[]" not in request.files:
        return api_error("No PET DICOM files provided for validation.", "MISSING_FILES", 400)

    files = request.files.getlist("files[]") if "files[]" in request.files else [request.files["file"]]
    if not files or not files[0].filename:
        return api_error("Empty files submitted.", "EMPTY_FILE", 400)

    analysis_id = generate_analysis_id("PET-VAL")
    temp_dir = os.path.join(Config.UPLOAD_FOLDER, f"val_{analysis_id}")
    os.makedirs(temp_dir, exist_ok=True)

    try:
        saved_paths = []
        for f in files:
            fname = f.filename
            if allowed_file(fname, Config.ALLOWED_ARCHIVE_EXTENSIONS):
                # Save and extract archive
                arch_path = os.path.join(temp_dir, fname)
                f.save(arch_path)
                extracted = extract_archive(arch_path, os.path.join(temp_dir, "extracted"))
                saved_paths.extend(extracted)
            elif allowed_file(fname, Config.ALLOWED_DICOM_EXTENSIONS) or "." not in fname:
                dcm_path = os.path.join(temp_dir, fname)
                f.save(dcm_path)
                saved_paths.append(dcm_path)

        if not saved_paths:
            return api_error("No DICOM files found in the upload.", "NO_DICOM_FOUND", 400)

        val_result = validate_pet_upload(saved_paths)
        if not val_result.get("valid", False):
            return api_error(val_result.get("error", "Invalid PET DICOM series."), "VALIDATION_FAILED", 400)

        return api_success(val_result, message="PET series validated successfully.")

    except Exception as e:
        logger.error(f"PET validation error: {e}", exc_info=True)
        return api_error("Unable to process the uploaded PET series.", "PET_PROCESS_ERROR", 400)
    finally:
        cleanup_directory(temp_dir)

@pet_bp.route("/api/pet/analyze", methods=["POST"])
def analyze_pet():
    """
    POST /api/pet/analyze
    Executes full 3D PET DICOM reconstruction and 5-fold nnU-Net GTV segmentation pipeline.
    """
    if "file" not in request.files and "files[]" not in request.files:
        return api_error("No PET DICOM files provided for analysis.", "MISSING_FILES", 400)

    files = request.files.getlist("files[]") if "files[]" in request.files else [request.files["file"]]
    if not files or not files[0].filename:
        return api_error("Empty files submitted.", "EMPTY_FILE", 400)

    analysis_id = generate_analysis_id("PET")
    pet_upload_dir = os.path.join(Config.UPLOAD_FOLDER, f"upload_{analysis_id}")
    os.makedirs(pet_upload_dir, exist_ok=True)

    try:
        primary_file = files[0]
        # Handle single ZIP upload
        if len(files) == 1 and allowed_file(primary_file.filename, Config.ALLOWED_ARCHIVE_EXTENSIONS):
            saved_archive, orig_name = save_uploaded_file(primary_file, subfolder=f"pet_{analysis_id}")
            result = run_pet_segmentation(saved_archive, analysis_id)
        else:
            # Handle multiple DICOM files
            orig_name = primary_file.filename or f"pet_series_{len(files)}_slices"
            for f in files:
                f_path = os.path.join(pet_upload_dir, f.filename)
                f.save(f_path)
            result = run_pet_segmentation(pet_upload_dir, analysis_id)

        if not result.get("success", False):
            return api_error(result.get("error", "PET analysis could not be completed."), "PET_ERROR", 400)

        # Commit record to SQLite DB
        db_record = save_analysis(
            analysis_id=analysis_id,
            modality="PET",
            filename=orig_name,
            prediction=result.get("prediction", "PET Series Analyzed"),
            confidence=result.get("confidence"),
            inference_time=result.get("inference_time", 0.0),
            model_name=Config.get_pet_metrics()["model_name"],
            result_path=result.get("primary_preview"),
            metadata={
                "slice_count": result.get("slice_count"),
                "dimensions": result.get("dimensions"),
                "pixel_spacing": result.get("pixel_spacing"),
                "slice_thickness": result.get("slice_thickness"),
                "gtv_detected": result.get("gtv_detected"),
                "tumor_volume_cm3": result.get("tumor_volume_cm3"),
                "tumor_voxels": result.get("tumor_voxels"),
                "slice_range": result.get("slice_range"),
                "bounding_box": result.get("bounding_box"),
                "reported_mean_dice": result.get("reported_mean_dice"),
                "model_framework": result.get("model_framework")
            },
            user_id=session.get("user_id"),
            username=session.get("username", "demo_doctor")
        )

        result["id"] = db_record.id
        return api_success(result, message="PET 3D volume reconstruction & 5-fold ensemble analysis completed.")

    except Exception as e:
        logger.error(f"PET Analysis failed: {e}", exc_info=True)
        return api_error(
            "Unable to process the uploaded PET series.",
            "PET_INFERENCE_ERROR", 500,
            details={"message": str(e)}
        )
    finally:
        cleanup_directory(pet_upload_dir)

@pet_bp.route("/api/pet/status/<analysis_id>", methods=["GET"])
def pet_status(analysis_id):
    """
    GET /api/pet/status/<analysis_id>
    Check analysis status.
    """
    record = get_analysis_by_id(analysis_id)
    if not record:
        return api_error("Analysis record not found.", "NOT_FOUND", 404)
    return api_success({
        "analysis_id": record.analysis_id,
        "status": record.status,
        "prediction": record.prediction,
        "created_at": record.created_at.isoformat() if record.created_at else None
    })

@pet_bp.route("/api/pet/result/<analysis_id>", methods=["GET"])
def pet_result(analysis_id):
    """
    GET /api/pet/result/<analysis_id>
    Retrieve analysis result details from DB.
    """
    record = get_analysis_by_id(analysis_id)
    if not record:
        return api_error("Analysis record not found.", "NOT_FOUND", 404)
    return api_success(record.to_dict())

@pet_bp.route("/api/pet/download/<analysis_id>", methods=["GET"])
def download_pet_artifacts(analysis_id):
    """
    GET /api/pet/download/<analysis_id>
    Download clinical ZIP containing 3D NIfTI segmentation mask (.nii.gz) and summary report JSON.
    """
    gen_dir = os.path.join(Config.GENERATED_FOLDER, analysis_id)
    nii_path = os.path.join(gen_dir, "segmentation_mask.nii.gz")
    
    record = get_analysis_by_id(analysis_id)
    meta = record.extra_metadata if record else {}

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as z:
        if os.path.exists(nii_path):
            z.write(nii_path, arcname=f"{analysis_id}_gtv_mask.nii.gz")
        
        # Add summary report JSON
        summary_info = {
            "analysis_id": analysis_id,
            "modality": "PET",
            "model": "nnU-Net v2 (3D Full Resolution 5-Fold Ensemble)",
            "benchmark_mean_dice": "69.62%",
            "prediction": record.prediction if record else "N/A",
            "metadata": meta,
            "medical_disclaimer": Config.MEDICAL_DISCLAIMER
        }
        z.writestr("analysis_summary.json", json.dumps(summary_info, indent=4))

    zip_buffer.seek(0)
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"{analysis_id}_pet_segmentation_export.zip"
    )
