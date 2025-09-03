# deepfake_module.py
import logging
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torchvision import transforms
from transformers import CLIPModel
from collections import OrderedDict
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# --- Model Architecture ---
class DeepfakeCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").vision_model
        self.head = nn.Linear(1024, 2)

    def forward(self, image):
        features = self.backbone(image)['pooler_output']
        prediction = self.head(features)
        return prediction

# --- Classifier Service Class ---
class DeepfakeClassifier:
    def __init__(self, config_path: str, weights_path: str):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        logger.info(f"--- DeepfakeClassifier: Initializing on device: {self.device} ---")

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        self.model = DeepfakeCLIP().to(self.device)
        logger.info("DeepfakeClassifier: Loading weights...")
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        
        if 'state_dict' in checkpoint: checkpoint = checkpoint['state_dict']
        
        new_weights = OrderedDict([(k.replace('module.', ''), v) for k, v in checkpoint.items()])
        self.model.load_state_dict(new_weights, strict=True)
        self.model.eval()
        logger.info("DeepfakeClassifier: Model loaded successfully.")

        self.transform = transforms.Compose([
            transforms.Resize((config['resolution'], config['resolution'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=config['mean'], std=config['std'])
        ])

    def predict(self, face_image_bgr: np.ndarray) -> dict:
        """Classifies a single face crop image (in BGR format from OpenCV)."""
        image_rgb = cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            fake_score = probabilities[1].item()
            label = 'fake' if fake_score > 0.01 else 'real'
            
        return {'label': label, 'fake_score': fake_score}