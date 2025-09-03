 # face_recognition/database_manager.py
import logging
import chromadb
import numpy as np

logger = logging.getLogger(__name__)

class ChromaDBManager:
    def __init__(self, db_path: str = "./identity_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name="user_identities")
        logger.info("ChromaDB connection established. Collection 'user_identities' is ready.")

    def add_identity(self, user_id: str, username: str, password_hash: str, embedding: np.ndarray):
        self.collection.add(
            embeddings=[embedding.tolist()],
            metadatas=[{"user_id": user_id, "username": username, "password_hash": password_hash}],
            ids=[user_id]
        )
        logger.info(f"Successfully added identity for '{username}' with ID '{user_id}'.")

    def find_user_by_username(self, username: str):
        result = self.collection.get(where={"username": username})
        # Return the result only if IDs were found
        return result if result and result['ids'] else None

    def search_for_face(self, embedding: np.ndarray, top_k: int = 1):
        if self.collection.count() == 0:
            return None
        return self.collection.query(query_embeddings=[embedding.tolist()], n_results=top_k)