from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

def init_db(app):
    """Initialize database with Flask app, create all tables, and ensure default demo clinician."""
    db.init_app(app)
    with app.app_context():
        db.create_all()
        
        # Auto-migrate columns in SQLite if existing table was created prior to auth
        try:
            with db.engine.connect() as conn:
                res = conn.execute(db.text("PRAGMA table_info(analyses)"))
                cols = [row[1] for row in res.fetchall()]
                if "user_id" not in cols:
                    conn.execute(db.text("ALTER TABLE analyses ADD COLUMN user_id INTEGER"))
                if "username" not in cols:
                    conn.execute(db.text("ALTER TABLE analyses ADD COLUMN username VARCHAR(64)"))
                conn.commit()
        except Exception as e:
            pass

        # Clean up any leftover demo user
        try:
            from .models import User
            demo = User.query.filter_by(username="demo_doctor").first()
            if demo:
                db.session.delete(demo)
                db.session.commit()
        except Exception:
            pass

def create_user(username, email, password, full_name="Clinician", role="Neuro-Oncologist / Researcher", institution="Medical Imaging Center"):
    """Create a new user account."""
    from .models import User
    user = User(
        username=username.strip().lower(),
        email=email.strip().lower(),
        full_name=full_name.strip(),
        role=role.strip(),
        institution=institution.strip()
    )
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    return user

def get_user_by_username(username: str):
    """Find user by username."""
    from .models import User
    if not username:
        return None
    return User.query.filter_by(username=username.strip().lower()).first()

def get_user_by_id(user_id: int):
    """Find user by numeric ID."""
    from .models import User
    if not user_id:
        return None
    return db.session.get(User, user_id)

def save_analysis(
    analysis_id: str,
    modality: str,
    filename: str,
    prediction: str,
    inference_time: float,
    model_name: str,
    confidence: float = None,
    probabilities: dict = None,
    result_path: str = None,
    mask_path: str = None,
    overlay_path: str = None,
    metrics: dict = None,
    metadata: dict = None,
    status: str = "Completed",
    user_id: int = None,
    username: str = None
):
    """Convenience helper to create and commit an Analysis record."""
    from .models import Analysis
    analysis = Analysis(
        analysis_id=analysis_id,
        modality=modality,
        filename=filename,
        prediction=prediction,
        confidence=confidence,
        inference_time=inference_time,
        model_name=model_name,
        result_path=result_path,
        mask_path=mask_path,
        overlay_path=overlay_path,
        status=status,
        user_id=user_id,
        username=username or "demo_doctor"
    )
    if probabilities:
        analysis.probabilities = probabilities
    if metrics:
        analysis.metrics = metrics
    if metadata:
        analysis.extra_metadata = metadata

    db.session.add(analysis)
    db.session.commit()
    return analysis

def get_analysis_by_id(analysis_id: str):
    """Retrieve an Analysis record by its unique analysis_id string."""
    from .models import Analysis
    return Analysis.query.filter_by(analysis_id=analysis_id).first()
