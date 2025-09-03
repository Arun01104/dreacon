# face_recognition/pipeline.py
import logging
import yaml
import torch
import numpy as np
from PIL import Image
import cv2
from facenet_pytorch import MTCNN, InceptionResnetV1

logger = logging.getLogger(__name__)

class FacePipeline:
    """
    Orchestrates face detection and embedding generation using facenet-pytorch.
    This class now also returns the aligned face crops.
    """
    def __init__(self, config_path: str = 'config.yaml'):
        logger.info("Initializing Face Pipeline with facenet-pytorch...")
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)['facenet']

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Running facenet-pytorch models on device: {self.device}")

        self.mtcnn = MTCNN(
            image_size=self.config['image_size'],
            margin=self.config['margin'],
            min_face_size=self.config['min_face_size'],
            keep_all=True,
            device=self.device
        )
        self.resnet = InceptionResnetV1(pretrained=self.config['pretrained_model']).eval().to(self.device)
        logger.info("Face Pipeline initialized successfully.")

    def process_image(self, image: np.ndarray) -> list:
        """
        Finds all faces and returns their bboxes, aligned crops, and embeddings.
        """
        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        with torch.no_grad():
            boxes, _ = self.mtcnn.detect(image_pil)
            if boxes is None: return []

            face_tensors = self.mtcnn(image_pil)
            if face_tensors is None: return []
            
            face_tensors = face_tensors.to(self.device)
            embeddings = self.resnet(face_tensors)
            
            embeddings_np = embeddings.detach().cpu().numpy()
            
            # --- NEW: Convert face tensors to OpenCV-compatible format ---
            aligned_crops_np = []
            for tensor in face_tensors:
                # Convert tensor from [-1, 1] to [0, 255] and to numpy
                arr = (tensor.permute(1, 2, 0).cpu().numpy() + 1) * 127.5
                # Convert from RGB to BGR for OpenCV
                arr_bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
                aligned_crops_np.append(arr_bgr)
            # -------------------------------------------------------------

        results = []
        for i in range(len(boxes)):
            results.append({
                "bbox": boxes[i].tolist(),
                "aligned_crop": aligned_crops_np[i], # <-- ADD THE ALIGNED CROP
                "embedding": embeddings_np[i]
            })
            
        return results