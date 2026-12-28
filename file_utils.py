import os
import uuid
import re
import shutil
import zipfile
import tarfile
from datetime import datetime
from werkzeug.utils import secure_filename
from config import Config

def generate_analysis_id(prefix: str = "AN") -> str:
    """Generate a unique, clean analysis ID like AN-20260823-7F2A."""
    date_str = datetime.utcnow().strftime("%Y%m%d")
    short_uuid = uuid.uuid4().hex[:6].upper()
    return f"{prefix}-{date_str}-{short_uuid}"

def allowed_file(filename: str, allowed_extensions: set = None) -> bool:
    """Check if filename extension is permitted."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    allowed = allowed_extensions or Config.ALLOWED_EXTENSIONS
    return ext in allowed

def sanitize_filename(filename: str) -> str:
    """Safely sanitize uploaded filenames while preserving extension."""
    clean = secure_filename(filename)
    if not clean:
        clean = f"upload_{uuid.uuid4().hex[:8]}"
    return clean

def save_uploaded_file(file_storage, subfolder: str = "") -> tuple[str, str]:
    """
    Save an uploaded file securely into the upload directory.
    Returns (saved_file_path, unique_token_or_filename).
    """
    orig_name = sanitize_filename(file_storage.filename)
    file_uuid = uuid.uuid4().hex
    ext = orig_name.rsplit(".", 1)[1].lower() if "." in orig_name else "bin"
    unique_name = f"{file_uuid}_{orig_name}"
    
    target_dir = os.path.join(Config.UPLOAD_FOLDER, subfolder) if subfolder else Config.UPLOAD_FOLDER
    os.makedirs(target_dir, exist_ok=True)
    
    file_path = os.path.join(target_dir, unique_name)
    file_storage.save(file_path)
    return file_path, orig_name

def extract_archive(archive_path: str, extract_to: str) -> list[str]:
    """
    Extract a ZIP or TAR archive safely into a target folder.
    Returns list of extracted file paths.
    """
    os.makedirs(extract_to, exist_ok=True)
    extracted_files = []
    
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            for member in zip_ref.namelist():
                # Path traversal protection
                filename = os.path.basename(member)
                if not filename or member.startswith('__MACOSX') or filename.startswith('.'):
                    continue
                # Extract into target folder
                target_path = os.path.join(extract_to, filename)
                with zip_ref.open(member) as source, open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)
                extracted_files.append(target_path)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            for member in tar_ref.getmembers():
                if not member.isfile():
                    continue
                filename = os.path.basename(member.name)
                if not filename or filename.startswith('.'):
                    continue
                target_path = os.path.join(extract_to, filename)
                with tar_ref.extractfile(member) as source, open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)
                extracted_files.append(target_path)
                
    return extracted_files

def cleanup_directory(dir_path: str):
    """Safely remove a directory and all its contents."""
    if os.path.exists(dir_path) and os.path.isdir(dir_path):
        try:
            shutil.rmtree(dir_path)
        except Exception:
            pass
