# main_api.py
import logging
import cv2
import numpy as np
import yaml
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from typing import List
from passlib.context import CryptContext
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from verify_ai_service import VerifyAIService

# --- Basic Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
app = FastAPI(title="VerifyAI - Identity Protection Service")

# --- Mount the static directory ---
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Load the ENTIRE configuration file ONCE on Startup ---
with open('config.yaml', 'r') as f:
    master_config = yaml.safe_load(f)

# --- Initialize the Core Service (Loads all models ONCE on startup) ---
service = VerifyAIService(config_path='config.yaml')
API_KEY_HEADER = APIKeyHeader(name="X-User-ID")
VERIFICATION_THRESHOLD = master_config['verification']['cosine_threshold']
DISTANCE_THRESHOLD = np.sqrt(2 * (1 - VERIFICATION_THRESHOLD))


# --- API Endpoints ---
@app.post("/signup", tags=["User Management"])
async def signup(username: str = Form(...), password: str = Form(...), files: List[UploadFile] = File(...)):
    """
    Registers a new user with their username, password, and 3 face images.
    Returns a unique user_id upon successful registration.
    """
    result = service.register_user(username, password, files)
    if result['status'] == 'error':
        raise HTTPException(status_code=409, detail=result['message'])
    return result


@app.post("/login", tags=["User Management"])
async def login(username: str = Form(...), password: str = Form(...)):
    """
    Authenticates a user and returns their user_id, which acts as their API key for the dashboard.
    """
    user_data = service.identity_db.find_user_by_username(username)
    if not user_data or not user_data.get('ids'):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    
    # --- CORRECTED DATA ACCESS ---
    # We access the first item of the lists directly. This is safer.
    try:
        password_hash = user_data['metadatas'][0]['password_hash']
        user_id = user_data['ids'][0]
    except (IndexError, TypeError):
        # This handles cases where the returned data is malformed or empty
        raise HTTPException(status_code=500, detail="Error retrieving user data from database.")
    # -----------------------------

    if not service.verify_password(password, password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
        
    return {"status": "success", "message": "Login successful. Use your user_id as the 'X-User-ID' header for dashboard access.", "user_id": user_id}


@app.get("/dashboard", tags=["User Dashboard"])
async def get_dashboard(user_id: str = Depends(API_KEY_HEADER)):
    """
    Fetches all logged impersonation incidents for the logged-in user.
    Requires the 'X-User-ID' header for authentication.
    """
    incidents = service.incident_db.get_incidents_for_user(user_id)
    if not incidents:
        return {"incidents": [], "message": "No impersonation incidents have been detected for your account."}
    return {"incidents": incidents}


@app.post("/check-image", tags=["Partner Platform API"])
async def check_image(
    source_platform: str = Form("Unknown Platform"), 
    file: UploadFile = File(...)
):
    """
    Checks an anonymous image for registered faces and potential deepfakes.
    This is the primary endpoint for partner apps.
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Only image files are supported.")

    image_bytes = await file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    result = service.check_and_protect_image(image, source_platform)
    
    return result


# --- Endpoint to serve the Frontend ---
@app.get("/", include_in_schema=False)
async def read_index():
    """Serves the main HTML frontend."""
    return FileResponse('index.html')