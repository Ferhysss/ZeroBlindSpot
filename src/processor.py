from PyQt5.QtCore import QThread, pyqtSignal
import cv2
import torch
import numpy as np
import os
import yaml
import logging

class VideoProcessor(QThread):
    frame_processed = pyqtSignal(np.ndarray, list, int)
    finished = pyqtSignal()

    def __init__(self, video_path, yolo_model, cnn_model, parameters, project_dir, device):
        super().__init__()
        self.video_path = video_path
        self.yolo_model = yolo_model
        self.cnn_model = cnn_model
        self.parameters = parameters
        self.project_dir = project_dir
        self.device = device
        self._running = True

    def run(self):
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise ValueError("Не удалось открыть видео")
            frame_count = 0
            frame_index = 0

            while cap.isOpened() and self._running:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % self.parameters["frame_rate"] == 0:
                    # Сохранение кадра
                    frame_path = os.path.join(self.project_dir, "frames", f"frame_{frame_index}.jpg")
                    cv2.imwrite(frame_path, frame)

                    # YOLO детекция
                    results = self.yolo_model.predict(frame, conf=self.parameters["yolo_conf"])
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    classes = results[0].boxes.cls.cpu().numpy()
                    bbox = []
                    yolo_class_id = 0
                    if len(boxes) > 0:
                        best_idx = confs.argmax()
                        bbox = boxes[best_idx].tolist()
                        yolo_class_id = int(classes[best_idx])
                    with open(os.path.join(self.project_dir, "annotations", f"frame_{frame_index}.yaml"), "w", encoding='utf-8') as f:
                        yaml.safe_dump({"class": "bucket", "bbox": bbox, "yolo_class_id": yolo_class_id}, f)

                    # CNN классификация
                    class_id = 0
                    if len(bbox) > 0:
                        img = cv2.resize(frame, (224, 224))
                        img = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
                        img_tensor = torch.tensor(img).unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            pred = self.cnn_model(img_tensor)
                            class_id = pred.argmax().item()
                            logging.info(f"CNN class_id: {class_id} for frame {frame_index}")
                        if class_id not in [0, 1, 2]:
                            logging.warning(f"Invalid CNN class_id: {class_id}, defaulting to 0")
                            class_id = 0
                        with open(os.path.join(self.project_dir, "cnn_annotations", f"frame_{frame_index}.yaml"), "w", encoding='utf-8') as f:
                            yaml.safe_dump({"class_id": class_id, "yolo_class_id": yolo_class_id}, f)

                    self.frame_processed.emit(frame, bbox, class_id)
                    frame_index += 1

                frame_count += 1

            cap.release()
            self.finished.emit()
        except Exception as e:
            logging.error(f"VideoProcessor error: {str(e)}")
            self.finished.emit()

    def stop(self):
        self._running = False
        self.wait()