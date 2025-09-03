# verify_ai_service.py (Final, Corrected Version)

import logging

import uuid

import cv2

import numpy as np

import yaml

from passlib.context import CryptContext



from face_recognition.pipeline import FacePipeline

from face_recognition.database_manager import ChromaDBManager

from face_recognition.incident_manager import IncidentManager

from deepfake_module import DeepfakeClassifier



logger = logging.getLogger(__name__)



class VerifyAIService:

  """Core logic for the VerifyAI Hub."""

  def __init__(self, config_path='config.yaml'):

    with open(config_path, 'r') as f:

      self.config = yaml.safe_load(f)



    cfg = self.config



    # --- MODEL & DB INITIALIZATION (Happens only once on startup) ---

    self.face_pipeline = FacePipeline(config_path=config_path)

    self.identity_db = ChromaDBManager()

    self.incident_db = IncidentManager(

      connection_string=cfg['mongo_db']['connection_string'],

      db_name=cfg['mongo_db']['db_name']

    )

    self.deepfake_detector = DeepfakeClassifier(

      config_path=cfg['deepfake_detection']['config_path'],

      weights_path=cfg['deepfake_detection']['model_path']

    )

    # -----------------------------------------------------------------



    self.pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

    self.verification_threshold = cfg['verification']['cosine_threshold']

    self.deepfake_block_threshold = cfg['deepfake_detection']['block_threshold']

    self.distance_threshold = np.sqrt(2 * (1 - self.verification_threshold))



  def _get_password_hash(self, password):

    return self.pwd_context.hash(password)



  def verify_password(self, plain_password, hashed_password):

    return self.pwd_context.verify(plain_password, hashed_password)



  def register_user(self, username: str, password: str, image_files: list):

    if self.identity_db.find_user_by_username(username):

      return {"status": "error", "message": "Username already exists."}



    successful_embeddings = []

    for file in image_files:

      try:

        file.file.seek(0)

        image_bytes = file.file.read()

        nparr = np.frombuffer(image_bytes, np.uint8)

        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)



        embeddings_data = self.face_pipeline.process_image(image)

        if len(embeddings_data) == 1:

          successful_embeddings.append(embeddings_data[0]['embedding'])

        else:

          logger.warning(f"Skipping enrollment image {file.filename}: Found {len(embeddings_data)} faces.")

      except Exception as e:

        logger.error(f"Error processing file {file.filename}: {e}")



    if len(successful_embeddings) < 2:

      return {"status": "error", "message": "Could not extract a clear, single face from at least 2 of the provided images."}



    master_template = np.mean(successful_embeddings, axis=0)

    master_template /= np.linalg.norm(master_template)



    search_result = self.identity_db.search_for_face(master_template)

    if search_result and search_result['distances'][0][0] <= self.distance_threshold:

      existing_user = search_result['metadatas'][0][0]['username']

      return {"status": "error", "message": f"This face is too similar to an existing user: {existing_user}."}



    user_id = str(uuid.uuid4())

    password_hash = self._get_password_hash(password)

    self.identity_db.add_identity(user_id, username, password_hash, master_template)

    return {"status": "success", "message": f"User {username} registered successfully.", "user_id": user_id}



  def check_and_protect_image(self, image: np.ndarray, source_platform: str = "Unknown"):

    """

    Final, robust security workflow.

    1. Finds all faces. If none, allow.

    2. For EACH face, it checks for deepfakes. If ANY face's score is above the threshold, block.

    3. If a deepfake is found, it then checks if it was an impersonation and logs it.

    """

    processed_faces = self.face_pipeline.process_image(image)

    if not processed_faces:

      return {"decision": "allow", "reason": "No faces found in content."}



    for face_data in processed_faces:

      aligned_face_crop = face_data['aligned_crop']



      if aligned_face_crop.size == 0:

        continue



      deepfake_result = self.deepfake_detector.predict(aligned_face_crop)

      logger.info(f"Deepfake detection result: {deepfake_result}")



      # --- THE FINAL, CORRECTED LOGIC ---

      # The decision is now based ONLY on the score vs. the threshold.

      if deepfake_result['fake_score'] > self.deepfake_block_threshold:



        # --- Impersonation Check (Protection Layer 2) ---

        # This check only runs AFTER we've decided to block the image.

        embedding = face_data['embedding']

        search_result = self.identity_db.search_for_face(embedding)



        if search_result and search_result['distances'][0][0] <= self.distance_threshold:

          # It IS an impersonation! Log the incident for the user's dashboard.

          match_meta = search_result['metadatas'][0][0]

          victim_username = match_meta['username']

          victim_user_id = match_meta['user_id']



          self.incident_db.log_incident(

            victim_user_id=victim_user_id, victim_username=victim_username,

            source_platform=source_platform, deepfake_score=deepfake_result['fake_score']

          )

          return {

            "decision": "block", 

            "reason": f"High-confidence deepfake impersonation of user '{victim_username}' detected.",

            "details": deepfake_result

          }

        else:

          # It's a deepfake, but not of a registered user. Still block it.

          return {

            "decision": "block",

            "reason": "High-confidence deepfake content detected (anonymous user).",

            "details": deepfake_result

          }



    # If the loop completes and no faces were flagged as deepfakes, allow the post.

    return {"decision": "allow", "reason": "Content passed all checks."}