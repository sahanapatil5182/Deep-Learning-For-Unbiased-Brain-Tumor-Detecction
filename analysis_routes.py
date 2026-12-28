import os
import shutil
import logging
from flask import request, render_template, session

from . import analysis_bp
from config import Config
from database.database import db
from database.models import Analysis
from utils.response_utils import api_success, api_error

logger = logging.getLogger(__name__)

@analysis_bp.route("/api/analysis", methods=["GET"])
def list_analyses():
    """
    GET /api/analysis
    Returns list of analyses with optional modality filter and pagination.
    """
    modality = request.args.get("modality")
    limit = int(request.args.get("limit", 100))
    
    query = Analysis.query
    
    # Filter by current user
    if session.get("user_id"):
        query = query.filter(Analysis.user_id == session.get("user_id"))
        
    if modality and modality.upper() in ["MRI", "CT", "PET"]:
        query = query.filter(Analysis.modality == modality.upper())
        
    analyses = query.order_by(Analysis.created_at.desc()).limit(limit).all()
    return api_success({
        "total": len(analyses),
        "analyses": [a.to_dict() for a in analyses]
    })

@analysis_bp.route("/api/analysis/<int:analysis_id>", methods=["GET"])
def get_analysis_by_id(analysis_id: int):
    """
    GET /api/analysis/<id>
    Returns single analysis record details.
    """
    analysis = Analysis.query.get(analysis_id)
    if not analysis:
        # Check by analysis_id string
        analysis = Analysis.query.filter_by(analysis_id=str(analysis_id)).first()
        
    if not analysis:
        return api_error("Analysis record not found.", "NOT_FOUND", 404)
        
    return api_success(analysis.to_dict())

@analysis_bp.route("/api/analysis/<string:unique_id>", methods=["GET"])
def get_analysis_by_uid(unique_id: str):
    """
    GET /api/analysis/<unique_id>
    Returns single analysis record details by unique analysis string.
    """
    analysis = Analysis.query.filter_by(analysis_id=unique_id).first()
    if not analysis:
        try:
            int_id = int(unique_id)
            analysis = Analysis.query.get(int_id)
        except ValueError:
            pass

    if not analysis:
        return api_error("Analysis record not found.", "NOT_FOUND", 404)
        
    return api_success(analysis.to_dict())

@analysis_bp.route("/api/analysis/<int:analysis_id>", methods=["DELETE"])
def delete_analysis(analysis_id: int):
    """
    DELETE /api/analysis/<id>
    Deletes an analysis record and cleans up associated generated visual artifacts.
    """
    analysis = Analysis.query.get(analysis_id)
    if not analysis:
        return api_error("Analysis record not found.", "NOT_FOUND", 404)

    uid = analysis.analysis_id
    try:
        # Remove generated artifact folder
        artifact_dir = os.path.join(Config.GENERATED_FOLDER, uid)
        if os.path.exists(artifact_dir):
            shutil.rmtree(artifact_dir, ignore_errors=True)

        db.session.delete(analysis)
        db.session.commit()
        return api_success({"deleted_id": analysis_id, "analysis_id": uid}, message="Analysis deleted successfully.")
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error deleting analysis {analysis_id}: {e}")
        return api_error("Failed to delete analysis record.", "DELETE_ERROR", 500)

@analysis_bp.route("/api/analysis/stats", methods=["GET"])
def get_analysis_stats():
    """
    GET /api/analysis/stats
    Aggregated dashboard statistics.
    """
    total = Analysis.query.count()
    mri_count = Analysis.query.filter_by(modality="MRI").count()
    ct_count = Analysis.query.filter_by(modality="CT").count()
    pet_count = Analysis.query.filter_by(modality="PET").count()
    
    # Recent 5 analyses
    recent = Analysis.query.order_by(Analysis.created_at.desc()).limit(5).all()

    return api_success({
        "total_analyses": total,
        "mri_analyses": mri_count,
        "ct_analyses": ct_count,
        "pet_analyses": pet_count,
        "recent_analyses": [a.to_dict() for a in recent]
    })

@analysis_bp.route("/analysis/<string:analysis_id>/report")
def report_page(analysis_id: str):
    """
    Render detailed AI Analysis Report page.
    """
    analysis = Analysis.query.filter_by(analysis_id=analysis_id).first()
    if not analysis:
        try:
            analysis = Analysis.query.get(int(analysis_id))
        except Exception:
            pass

    if not analysis:
        return render_template("report.html", analysis=None, error="Analysis record not found.")

    return render_template("report.html", analysis=analysis.to_dict(), error=None)

@analysis_bp.route("/api/analysis/pdf/<string:analysis_id>", methods=["GET"])
@analysis_bp.route("/analysis/<string:analysis_id>/pdf", methods=["GET"])
def download_analysis_pdf(analysis_id: str):
    """
    GET /api/analysis/pdf/<analysis_id>
    Generate and stream high-resolution clinical PDF report.
    """
    from flask import send_file, session
    from database import get_user_by_id, get_user_by_username
    from utils.pdf_generator import generate_clinical_pdf_report

    analysis = Analysis.query.filter_by(analysis_id=analysis_id).first()
    if not analysis:
        try:
            analysis = Analysis.query.get(int(analysis_id))
        except Exception:
            pass

    if not analysis:
        return api_error("Analysis record not found for PDF generation.", "NOT_FOUND", 404)

    # Resolve user
    user_dict = None
    if analysis.user_id:
        u = get_user_by_id(analysis.user_id)
        if u: user_dict = u.to_dict()
    elif analysis.username:
        u = get_user_by_username(analysis.username)
        if u: user_dict = u.to_dict()

    if not user_dict and session.get("user_id"):
        u = get_user_by_id(session.get("user_id"))
        if u: user_dict = u.to_dict()

    pdf_buffer = generate_clinical_pdf_report(analysis, user=user_dict)
    
    filename = f"{analysis.analysis_id}_Clinical_Report.pdf"
    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename
    )

