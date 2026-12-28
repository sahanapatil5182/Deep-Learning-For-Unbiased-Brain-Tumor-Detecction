import os
import platform
try:
    import psutil
except ImportError:
    psutil = None
import torch
from datetime import datetime
from flask import render_template, redirect, url_for, current_app

from . import system_bp
from config import Config
from inference import is_mri_model_loaded, is_ct_model_loaded, is_pet_model_loaded
from utils.response_utils import api_success, api_error

@system_bp.route("/api/health", methods=["GET"])
def health_check():
    """System health check endpoint."""
    return api_success({
        "status": "online",
        "app_name": Config.APP_NAME,
        "version": Config.APP_VERSION,
        "timestamp": datetime.utcnow().isoformat()
    })

@system_bp.route("/api/system/status", methods=["GET"])
def system_status():
    """Hardware and environment resource utilization status."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
    
    # Memory and CPU stats
    if psutil:
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        ram_total = round(mem.total / (1024**3), 2)
        ram_used = round(mem.used / (1024**3), 2)
        ram_pct = mem.percent
    else:
        cpu_pct = 0.0
        ram_total = 0.0
        ram_used = 0.0
        ram_pct = 0.0
    
    return api_success({
        "device": "CUDA" if cuda_available else "CPU",
        "device_name": gpu_name,
        "cuda_available": cuda_available,
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "cpu_usage_pct": cpu_pct,
        "ram_total_gb": ram_total,
        "ram_used_gb": ram_used,
        "ram_usage_pct": ram_pct
    })

@system_bp.route("/api/models/status", methods=["GET"])
def models_status():
    """Return live loaded status of all 3 modality AI models."""
    return api_success({
        "device": "CUDA" if torch.cuda.is_available() else "CPU",
        "models": {
            "MRI": {
                "name": Config.MRI_METRICS["model_name"],
                "status": "Loaded" if is_mri_model_loaded() else "Not Loaded",
                "is_loaded": is_mri_model_loaded(),
                "task": Config.MRI_METRICS["task"]
            },
            "CT": {
                "name": Config.CT_METRICS["model_name"],
                "status": "Loaded" if is_ct_model_loaded() else "Not Loaded",
                "is_loaded": is_ct_model_loaded(),
                "task": Config.CT_METRICS["task"]
            },
            "PET": {
                "name": Config.get_pet_metrics()["model_name"],
                "status": "Loaded" if is_pet_model_loaded() else "Not Loaded",
                "is_loaded": is_pet_model_loaded(),
                "task": Config.get_pet_metrics()["task"]
            }
        }
    })

@system_bp.route("/api/models/performance", methods=["GET"])
def models_performance():
    """Return historical test dataset benchmark metrics (strictly separated from user inference)."""
    return api_success({
        "mri": Config.MRI_METRICS,
        "ct": Config.CT_METRICS,
        "pet": Config.get_pet_metrics(),
        "disclaimer": Config.MEDICAL_DISCLAIMER
    })

# Page View Routes
@system_bp.route("/")
def index():
    return render_template("index.html")

@system_bp.route("/dashboard")
def dashboard():
    """Dashboard removed — redirect straight to MRI analysis."""
    return redirect(url_for("system.new_analysis"))

@system_bp.route("/analysis")
def new_analysis():
    return render_template("analysis.html")

@system_bp.route("/mri")
def mri_page():
    return render_template("mri.html")

@system_bp.route("/ct")
def ct_page():
    return render_template("ct.html")

@system_bp.route("/pet")
def pet_page():
    return render_template("pet.html")

@system_bp.route("/history")
def history_page():
    return render_template("history.html")

@system_bp.route("/performance")
def performance_page():
    return render_template("performance.html")

@system_bp.route("/about")
def about_page():
    return render_template("about.html")
