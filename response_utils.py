from flask import jsonify

def api_success(data: dict = None, message: str = "Success", status_code: int = 200):
    """Format a consistent JSON success response."""
    payload = {
        "success": True,
        "message": message
    }
    if data:
        payload.update(data)
    return jsonify(payload), status_code

def api_error(message: str, error_code: str = "ERROR", status_code: int = 400, details: dict = None):
    """Format a consistent, secure JSON error response without leaking stack traces."""
    payload = {
        "success": False,
        "error": message,
        "error_code": error_code
    }
    if details:
        payload["details"] = details
    return jsonify(payload), status_code
