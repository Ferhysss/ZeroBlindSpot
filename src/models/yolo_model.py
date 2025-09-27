import torch  # Добавляем импорт
from ultralytics import YOLO
import logging

class YoloModel:
    def __init__(self, weights):
        try:
            self.model = YOLO(weights)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            logging.info(f"YOLO model loaded: {weights}")
        except Exception as e:
            logging.error(f"YOLO model load failed: {str(e)}")
            raise

    def predict(self, frame, conf=0.5):
        return self.model(frame, conf=conf)