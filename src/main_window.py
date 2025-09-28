from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel, QComboBox, QMessageBox, QGraphicsView, QGraphicsScene
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import logging
import os
import cv2
import torch
import yaml
from glob import glob

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ZeroBlindSpot")
        self.setMinimumSize(1000, 600)
        self.video_path = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.parameters = {
            "frame_rate": 10,  # Увеличено для ускорения
            "yolo_conf": 0.5,
            "bucket_volume": 7.0  # Объём ковша 7 м³
        }
        self.scoop_count = 0
        self.dump_count = 0
        self.frames = []
        self.current_frame_index = 0
        self.yolo_model = None
        self.cnn_model = None
        self.project_dir = "data/temp"
        self.processor = None
        self._init_ui()

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Левая панель (управление)
        control_widget = QWidget()
        control_layout = QVBoxLayout(control_widget)

        # Выбор видео
        video_widget = QWidget()
        video_layout = QHBoxLayout(video_widget)
        select_video_button = QPushButton("Выбрать видео")
        select_video_button.clicked.connect(self._select_video)
        video_layout.addWidget(select_video_button)
        self.video_label = QLabel("Видео не выбрано")
        video_layout.addWidget(self.video_label)
        control_layout.addWidget(video_widget)

        # Выбор CPU/GPU
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU"])
        self.device_combo.setCurrentText("GPU" if torch.cuda.is_available() else "CPU")
        control_layout.addWidget(QLabel("Устройство:"))
        control_layout.addWidget(self.device_combo)

        # Параметры обработки
        self.frame_rate_combo = QComboBox()
        self.frame_rate_combo.addItems(["Каждый кадр (1)", "Каждый 2-й кадр (2)", "Каждый 5-й кадр (5)", "Каждый 10-й кадр (10)"])
        self.frame_rate_combo.setCurrentText("Каждый 10-й кадр (10)")
        self.frame_rate_combo.currentTextChanged.connect(self._update_frame_rate)
        control_layout.addWidget(QLabel("Частота кадров:"))
        control_layout.addWidget(self.frame_rate_combo)

        self.yolo_conf_combo = QComboBox()
        self.yolo_conf_combo.addItems(["0.3", "0.5", "0.7", "0.9"])
        self.yolo_conf_combo.setCurrentText("0.5")
        self.yolo_conf_combo.currentTextChanged.connect(self._update_yolo_conf)
        control_layout.addWidget(QLabel("Порог уверенности YOLO:"))
        control_layout.addWidget(self.yolo_conf_combo)

        # Кнопка обработки
        process_button = QPushButton("Обработать видео")
        process_button.clicked.connect(self._process_video)
        control_layout.addWidget(process_button)

        # Статистика
        self.stats_label = QLabel("Зачерпываний: 0\nВысыпаний: 0\nОбщее ковшей: 0\nОбъём: 0.0 м³")
        control_layout.addWidget(QLabel("Статистика:"))
        control_layout.addWidget(self.stats_label)
        control_layout.addStretch()

        main_layout.addWidget(control_widget, 1)

        # Правая панель (видео)
        self.graphics_view = QGraphicsView()
        self.scene = QGraphicsScene()
        self.graphics_view.setScene(self.scene)
        main_layout.addWidget(self.graphics_view, 3)

        # Стили
        try:
            with open("config/styles.qss", "r", encoding='utf-8') as f:
                self.setStyleSheet(f.read())
        except FileNotFoundError:
            logging.warning("styles.qss not found")

    def _select_video(self):
        video_path, _ = QFileDialog.getOpenFileName(self, "Выбрать видео", "", "Video Files (*.mp4 *.avi)")
        if video_path:
            self.video_path = video_path
            self.video_label.setText(os.path.basename(video_path))
            logging.info(f"Video selected: {video_path}")

    def _update_frame_rate(self, text):
        self.parameters["frame_rate"] = int(text.split("(")[1].strip(")"))
        logging.info(f"Frame rate updated: {self.parameters['frame_rate']}")

    def _update_yolo_conf(self, text):
        self.parameters["yolo_conf"] = float(text)
        logging.info(f"YOLO confidence updated: {self.parameters['yolo_conf']}")

    def _process_video(self):
        if not self.video_path:
            QMessageBox.critical(self, "Ошибка", "Видео не выбрано")
            return
        try:
            os.makedirs(self.project_dir, exist_ok=True)
            os.makedirs(os.path.join(self.project_dir, "frames"), exist_ok=True)
            os.makedirs(os.path.join(self.project_dir, "annotations"), exist_ok=True)
            os.makedirs(os.path.join(self.project_dir, "cnn_annotations"), exist_ok=True)
            os.makedirs(os.path.join(self.project_dir, "results"), exist_ok=True)

            # Инициализация моделей
            from models.yolo_model import YoloModel
            from models.cnn import SimpleCNN
            device = "cuda" if self.device_combo.currentText() == "GPU" and torch.cuda.is_available() else "cpu"
            self.yolo_model = YoloModel(os.path.join("models", "model.pt"), device=device)
            self.cnn_model = SimpleCNN().to(self.device)
            self.cnn_model.load_state_dict(torch.load(os.path.join("models", "bucket_cnn.pth"), map_location=self.device, weights_only=True))
            self.cnn_model.eval()

            # Обработка
            from processor import VideoProcessor
            self.scoop_count = 0
            self.dump_count = 0
            self.frames = []
            self.current_frame_index = 0
            self.processor = VideoProcessor(self.video_path, self.yolo_model, self.cnn_model, self.parameters, self.project_dir, device)
            self.processor.frame_processed.connect(self._update_frame)
            self.processor.finished.connect(self._on_processing_finished)
            self.processor.start()
            self.stats_label.setText("Обработка начата...")
            logging.info("Video processing started")
        except Exception as e:
            logging.error(f"Processing failed: {str(e)}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось обработать видео: {str(e)}")

    def _update_frame(self, frame, bbox, class_id):
        self.frames.append((frame, bbox, class_id))
        if class_id == 1:
            self.scoop_count += 1
        elif class_id == 2:
            self.dump_count += 1
        self._display_frame()

    def _on_processing_finished(self):
        total_buckets = self.scoop_count + self.dump_count
        total_volume = self.scoop_count * self.parameters["bucket_volume"]
        results = {
            "scoop_count": self.scoop_count,
            "dump_count": self.dump_count,
            "total_buckets": total_buckets,
            "total_volume_m3": total_volume,
            "bucket_volume_m3": self.parameters["bucket_volume"]
        }
        with open(os.path.join(self.project_dir, "results", "summary.yaml"), "w", encoding='utf-8') as f:
            yaml.safe_dump(results, f)

        # Сохранение обработанного видео
        if self.frames:
            frame = self.frames[0][0]
            height, width, _ = frame.shape
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(os.path.join(self.project_dir, "results", "processed.mp4"), fourcc, 30, (width, height))
            for frame, bbox, class_id in self.frames:
                if len(bbox) > 0:
                    x, y, x2, y2 = map(int, bbox)
                    cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
                    label_dict = {0: "Нейтральный", 1: f"Зачерпывание ({self.scoop_count})", 2: f"Высыпание ({self.dump_count})"}
                    label = label_dict.get(class_id, f"Неизвестный класс ({class_id})")
                    cv2.putText(frame, label.encode('utf-8').decode('windows-1251'), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
                out.write(frame)
            out.release()
            logging.info("Processed video saved to data/temp/results/processed.mp4")

        self.stats_label.setText(
            f"Зачерпываний: {self.scoop_count}\n"
            f"Высыпаний: {self.dump_count}\n"
            f"Общее ковшей: {total_buckets}\n"
            f"Объём: {total_volume:.2f} м³"
        )
        logging.info(f"Processing finished: {results}")
        self._start_playback()

    def _start_playback(self):
        self.current_frame_index = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self._display_frame)
        self.timer.start(1000 // 30)  # 30 FPS

    def _display_frame(self):
        if self.current_frame_index >= len(self.frames):
            self.timer.stop()
            return
        frame, bbox, class_id = self.frames[self.current_frame_index]
        if len(bbox) > 0:
            x, y, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
            label_dict = {0: "Нейтральный", 1: f"Зачерпывание ({self.scoop_count})", 2: f"Высыпание ({self.dump_count})"}
            label = label_dict.get(class_id, f"Неизвестный класс ({class_id})")
            cv2.putText(frame, label.encode('utf-8').decode('windows-1251'), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.scene.clear()
        self.scene.addPixmap(QPixmap.fromImage(q_img))
        self.graphics_view.fitInView(self.scene.itemsBoundingRect(), Qt.KeepAspectRatio)
        self.current_frame_index += 1

    def closeEvent(self, event):
        if self.processor and self.processor.isRunning():
            self.processor.stop()
        event.accept()