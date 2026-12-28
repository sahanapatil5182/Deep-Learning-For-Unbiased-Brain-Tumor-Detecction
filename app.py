import os
import sys
import logging
from flask import Flask, render_template
from flask_cors import CORS

from config import Config
from database import init_db
from routes import system_bp, mri_bp, ct_bp, pet_bp, analysis_bp
from routes.auth_routes import auth_bp, get_current_user
from inference import get_mri_model, get_mri_segmentation_model, get_ct_model, get_pet_model
from utils.response_utils import api_error

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("MBTAS")

def create_app(config_class=Config):
    """Application factory for Multimodal Brain Tumor Analysis System."""
    app = Flask(__name__)
    app.config.from_object(config_class)
    app.secret_key = getattr(config_class, "SECRET_KEY", "mbtas-clinical-ai-secure-secret-key-2026")

    # Enable CORS for all REST API endpoints
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Initialize Database
    init_db(app)

    # Register Blueprints
    app.register_blueprint(system_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(mri_bp)
    app.register_blueprint(ct_bp)
    app.register_blueprint(pet_bp)
    app.register_blueprint(analysis_bp)

    # Global Context Processor for Templates
    @app.context_processor
    def inject_global_vars():
        return {
            "app_name": Config.APP_NAME,
            "app_short_name": Config.APP_SHORT_NAME,
            "app_subtitle": Config.APP_SUBTITLE,
            "app_description": Config.APP_DESCRIPTION,
            "app_version": Config.APP_VERSION,
            "current_user": get_current_user(),
            "mri_metrics": Config.MRI_METRICS,
            "mri_seg_metrics": Config.MRI_SEG_METRICS,
            "ct_metrics": Config.CT_METRICS,
            "pet_metrics": Config.get_pet_metrics()
        }

    # Error Handlers
    @app.errorhandler(404)
    def not_found_error(error):
        return render_template("base.html", error_code=404, error_message="Page Not Found"), 404

    @app.errorhandler(413)
    def request_entity_too_large(error):
        return api_error("The uploaded file exceeds the 500 MB maximum size limit.", "FILE_TOO_LARGE", 413)

    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Server error: {error}")
        return api_error("Internal server error encountered. Please check server logs.", "INTERNAL_ERROR", 500)

    # Preload Models Once on Startup
    with app.app_context():
        logger.info("Initializing Multimodal Brain Tumor Analysis Models")
        
        mri_model = get_mri_model()
        if mri_model is not None:
            logger.info("[OK] MRI Brain Tumor Classification model loaded.")
        else:
            logger.warning("[!] MRI classification model not loaded (checkpoint missing).")

        mri_seg_model = get_mri_segmentation_model()
        if mri_seg_model is not None:
            logger.info("[OK] MRI 4-Class Brain Tumor Segmentation (ResNet-34 U-Net) loaded.")
        else:
            logger.warning("[!] MRI segmentation model not loaded (checkpoint missing).")

        ct_model = get_ct_model()
        if ct_model is not None:
            logger.info("[OK] CT Brain Tumor Classification model loaded.")
        else:
            logger.warning("[!] CT model not loaded (checkpoint missing).")

        pet_model = get_pet_model()
        if pet_model is not None:
            logger.info("[OK] PET nnU-Net model initialized.")
        else:
            logger.info("[INFO] PET model weights not configured (fallback mode active).")

    return app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")
    logger.info(f"Starting server on http://{host}:{port}")

    exclude_patterns = [
        os.path.join(os.path.dirname(__file__), "models"),
        os.path.join(os.path.dirname(__file__), "datasets_clean"),
        os.path.join(os.path.dirname(__file__), "instance"),
        os.path.join(os.path.dirname(__file__), "uploads"),
        os.path.join(os.path.dirname(__file__), "results"),
    ]

    app.run(
        host=host,
        port=port,
        debug=True,
        use_reloader=True,
        reloader_type="stat",
        exclude_patterns=exclude_patterns,
    )
