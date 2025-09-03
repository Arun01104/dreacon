# face_recognition/incident_manager.py
import logging
from pymongo import MongoClient
from datetime import datetime

logger = logging.getLogger(__name__)

class IncidentManager:
    """Manages all interactions with the MongoDB incidents database."""
    def __init__(self, connection_string: str = "mongodb://localhost:27017/", db_name: str = "verifyai_db"):
        try:
            self.client = MongoClient(connection_string)
            self.db = self.client[db_name]
            self.collection = self.db["incidents"]
            logger.info("MongoDB connection established. Collection 'incidents' is ready.")
        except Exception as e:
            logger.critical(f"Failed to connect to MongoDB: {e}")
            raise

    def log_incident(self, victim_user_id: str, victim_username: str, source_platform: str, deepfake_score: float):
        """Logs a new deepfake impersonation incident to the database."""
        incident_document = {
            "victim_user_id": victim_user_id,
            "victim_username": victim_username,
            "source_platform": source_platform,
            "deepfake_score": deepfake_score,
            "status": "Blocked",
            "timestamp": datetime.utcnow()
        }
        self.collection.insert_one(incident_document)
        logger.info(f"Logged deepfake incident for user '{victim_username}'.")

    def get_incidents_for_user(self, user_id: str) -> list:
        """Retrieves all logged incidents for a specific user."""
        incidents = self.collection.find({"victim_user_id": user_id}).sort("timestamp", -1)
        # Convert MongoDB cursor to a list of dicts, formatting the ObjectId
        return [{**inc, '_id': str(inc['_id'])} for inc in incidents]