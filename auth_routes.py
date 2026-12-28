import re
from flask import Blueprint, request, render_template, redirect, url_for, session, jsonify
from database import create_user, get_user_by_username, get_user_by_id, User
from utils import api_success, api_error

auth_bp = Blueprint("auth", __name__)

def get_current_user():
    """Retrieve logged-in user object from session. Returns None if not authenticated."""
    user_id = session.get("user_id")
    if user_id:
        u = get_user_by_id(user_id)
        if u:
            return u.to_dict()
    # Try session username as fallback (avoids duplicate lookup on every request)
    username = session.get("username")
    if username:
        u = get_user_by_username(username)
        if u:
            return u.to_dict()
    return None

@auth_bp.route("/login", methods=["GET"])
def login_page():
    """Render login page."""
    if "user_id" in session:
        return redirect(url_for("system.new_analysis"))
    return render_template("login.html")

@auth_bp.route("/register", methods=["GET"])
def register_page():
    """Render register page."""
    if "user_id" in session:
        return redirect(url_for("system.new_analysis"))
    return render_template("register.html")

@auth_bp.route("/logout", methods=["GET", "POST"])
def logout():
    """Logout current user and clear session."""
    session.clear()
    return redirect(url_for("auth.login_page"))

@auth_bp.route("/api/auth/login", methods=["POST"])
def api_login():
    """Authenticate user with username/email and password."""
    data = request.get_json(silent=True) or request.form
    username_or_email = (data.get("username") or data.get("email") or "").strip().lower()
    password = data.get("password", "")

    if not username_or_email or not password:
        return api_error("Username/Email and Password are required.", "INVALID_INPUT", 400)

    user = User.query.filter((User.username == username_or_email) | (User.email == username_or_email)).first()
    if not user or not user.check_password(password):
        return api_error("Invalid username/email or password.", "AUTH_FAILED", 401)

    # Set session
    session["user_id"] = user.id
    session["username"] = user.username
    session["full_name"] = user.full_name
    session["role"] = user.role

    return api_success({
        "user": user.to_dict(),
        "redirect_url": url_for("system.new_analysis")
    }, message="Login successful")

@auth_bp.route("/api/auth/register", methods=["POST"])
def api_register():
    """Register a new clinician/researcher account."""
    data = request.get_json(silent=True) or request.form
    username = (data.get("username") or "").strip().lower()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password", "")
    full_name = (data.get("full_name") or "Clinician").strip()
    role = (data.get("role") or "Neuro-Oncologist / Researcher").strip()
    institution = (data.get("institution") or "Medical Imaging Center").strip()

    if not username or not email or not password:
        return api_error("Username, email, and password are required.", "INVALID_INPUT", 400)

    if len(username) < 3:
        return api_error("Username must be at least 3 characters.", "INVALID_INPUT", 400)

    _EMAIL_RE = re.compile(r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$')
    if not _EMAIL_RE.match(email):
        return api_error("Please enter a valid email address (e.g. name@domain.com).", "INVALID_INPUT", 400)

    if len(password) < 6:
        return api_error("Password must be at least 6 characters long.", "WEAK_PASSWORD", 400)

    if get_user_by_username(username):
        return api_error(
            f"Username '{username}' already exists. Please choose a different username or sign in.",
            "USERNAME_EXISTS", 409
        )

    if User.query.filter_by(email=email).first():
        return api_error(
            f"An account with email '{email}' already exists. Please sign in or use a different email.",
            "EMAIL_EXISTS", 409
        )

    try:
        user = create_user(
            username=username,
            email=email,
            password=password,
            full_name=full_name,
            role=role,
            institution=institution
        )
        return api_success({
            "user": user.to_dict(),
            "redirect_url": url_for("auth.login_page")
        }, message="Account registered successfully")
    except Exception as e:
        return api_error(f"Registration failed: {str(e)}", "SERVER_ERROR", 500)

@auth_bp.route("/api/auth/me", methods=["GET"])
def api_me():
    """Return currently active user information."""
    cur_user = get_current_user()
    return api_success(cur_user)
