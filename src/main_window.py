from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel
import logging
import os

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ZeroBlindSpot")
        self.setMinimumSize(800, 600)
        self.video_path = ""
        self._init_ui()

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Выбор видео
        video_widget = QWidget()
        video_layout = QHBoxLayout(video_widget)
        select_video_button = QPushButton("Выбрать видео")
        select_video_button.clicked.connect(self._select_video)
        video_layout.addWidget(select_video_button)
        self.video_label = QLabel("Видео не выбрано")
        video_layout.addWidget(self.video_label)
        main_layout.addWidget(video_widget)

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