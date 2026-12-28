import json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from .database import db

class User(db.Model):
    """Registered clinician / researcher user account."""
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(128), nullable=False, default="Clinician")
    role = db.Column(db.String(64), nullable=False, default="Neuro-Oncologist / Researcher")
    institution = db.Column(db.String(128), nullable=True, default="Medical Imaging AI Center")
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    analyses = db.relationship("Analysis", backref="user_record", lazy=True)

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "institution": self.institution,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }


class Analysis(db.Model):
    """Stores inference records for MRI, CT, and PET analyses."""
    __tablename__ = "analyses"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.String(64), unique=True, nullable=False, index=True)
    modality = db.Column(db.String(16), nullable=False, index=True)  # 'MRI', 'CT', 'PET'
    filename = db.Column(db.String(255), nullable=False)
    prediction = db.Column(db.String(128), nullable=False)
    confidence = db.Column(db.Float, nullable=True)
    probabilities_json = db.Column(db.Text, nullable=True)
    inference_time = db.Column(db.Float, nullable=False, default=0.0)
    model_name = db.Column(db.String(128), nullable=False)
    status = db.Column(db.String(32), nullable=False, default="Completed")
    
    # User Association
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    username = db.Column(db.String(64), nullable=True, default="demo_doctor")

    # Visualization URLs / Paths
    result_path = db.Column(db.String(512), nullable=True)
    mask_path = db.Column(db.String(512), nullable=True)
    overlay_path = db.Column(db.String(512), nullable=True)
    
    # Optional Metrics (if ground-truth provided) & Metadata
    metrics_json = db.Column(db.Text, nullable=True)
    metadata_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    @property
    def probabilities(self):
        if self.probabilities_json:
            try:
                return json.loads(self.probabilities_json)
            except Exception:
                return None
        return None

    @probabilities.setter
    def probabilities(self, value):
        if value is not None:
            self.probabilities_json = json.dumps(value)
        else:
            self.probabilities_json = None

    @property
    def metrics(self):
        if self.metrics_json:
            try:
                return json.loads(self.metrics_json)
            except Exception:
                return None
        return None

    @metrics.setter
    def metrics(self, value):
        if value is not None:
            self.metrics_json = json.dumps(value)
        else:
            self.metrics_json = None

    @property
    def extra_metadata(self):
        if self.metadata_json:
            try:
                return json.loads(self.metadata_json)
            except Exception:
                return {}
        return {}

    @extra_metadata.setter
    def extra_metadata(self, value):
        if value is not None:
            self.metadata_json = json.dumps(value)
        else:
            self.metadata_json = None

    def to_dict(self):
        """Serialize database record into JSON-compatible dictionary."""
        return {
            "id": self.id,
            "analysis_id": self.analysis_id,
            "modality": self.modality,
            "filename": self.filename,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "inference_time": round(self.inference_time, 4),
            "model_name": self.model_name,
            "status": self.status,
            "user_id": self.user_id,
            "username": self.username or "demo_doctor",
            "result_path": self.result_path,
            "mask_path": self.mask_path,
            "overlay_path": self.overlay_path,
            "metrics": self.metrics,
            "metadata": self.extra_metadata,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }
