"""PyQt5 桌面端：选图 / 选视频 / 开摄像头，实时画框并导出检测报表。

界面三块：
  左：检测画面（等比缩放显示）
  右：缺陷计数表（类别 / 数量 / 最大置信度）
  上：工具栏（打开图片、打开视频、摄像头、停止、导出 CSV）
"""
from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from predict import Detector
from utils.vis import draw_detections, put_summary


def to_qimage(frame) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


class StreamWorker(QThread):
    """视频 / 摄像头线程，避免推理卡住 UI。"""

    frame_ready = pyqtSignal(object, dict)
    error = pyqtSignal(str)

    def __init__(self, detector: Detector, source, slice_size: int, overlap: float, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.source = source
        self.slice_size = slice_size
        self.overlap = overlap
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error.emit(f"打不开视频源：{self.source}")
            return
        last = time.time()
        while self._running:
            ok, frame = cap.read()
            if not ok:
                break
            dets = self.detector.infer(frame, slice_size=self.slice_size, overlap=self.overlap)
            counter = draw_detections(frame, dets, self.detector.names)
            put_summary(frame, counter, self.detector.names)
            fps = 1.0 / max(1e-6, time.time() - last)
            last = time.time()
            cv2.putText(frame, f"{fps:.1f} FPS", (frame.shape[1] - 130, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            self.frame_ready.emit(frame, dict(counter))
        cap.release()


class MainWindow(QMainWindow):
    def __init__(self, weights: str, slice_size: int = 0, overlap: float = 0.2):
        super().__init__()
        self.setWindowTitle("汽车零件表面缺陷检测 - YOLOv10")
        self.resize(1280, 760)

        self.detector = Detector(weights)
        self.slice_size = slice_size
        self.overlap = overlap
        self.worker: StreamWorker | None = None
        self.last_frame = None
        self.last_counter: Counter = Counter()

        central = QWidget()
        root = QVBoxLayout(central)

        bar = QHBoxLayout()
        self.btn_image = QPushButton("打开图片")
        self.btn_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_export = QPushButton("导出报表")
        for b in (self.btn_image, self.btn_video, self.btn_camera, self.btn_stop, self.btn_export):
            bar.addWidget(b)
        bar.addStretch(1)
        self.info = QLabel("就绪")
        bar.addWidget(self.info)
        root.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        self.view = QLabel("请选择图片 / 视频，或打开摄像头")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(720, 540)
        self.view.setStyleSheet("background:#111;color:#888;font-size:15px;")
        split.addWidget(self.view)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["类别", "数量", "最大置信度"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 90)
        split.addWidget(self.table)
        split.setSizes([900, 320])
        root.addWidget(split)
        self.setCentralWidget(central)

        self.btn_image.clicked.connect(self.pick_image)
        self.btn_video.clicked.connect(self.pick_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_stream)
        self.btn_export.clicked.connect(self.export_csv)

    # ---------------------------------------------------------------- 交互
    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)")
        if not path:
            return
        self.stop_stream()
        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "读取失败", "这张图读不出来")
            return
        t0 = time.time()
        dets = self.detector.infer(frame, slice_size=self.slice_size, overlap=self.overlap)
        counter = draw_detections(frame, dets, self.detector.names)
        put_summary(frame, counter, self.detector.names)
        cost = (time.time() - t0) * 1000
        self.show_frame(frame)
        self.update_table(dets, counter)
        self.info.setText(f"{Path(path).name} ｜ {sum(counter.values())} 个缺陷 ｜ {cost:.0f} ms")

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.start_stream(path)

    def open_camera(self):
        self.start_stream(0)

    def start_stream(self, source):
        self.stop_stream()
        self.worker = StreamWorker(self.detector, source, self.slice_size, self.overlap, self)
        self.worker.frame_ready.connect(self.on_stream_frame)
        self.worker.error.connect(lambda msg: QMessageBox.warning(self, "打开失败", msg))
        self.worker.start()
        self.info.setText(f"实时检测中：{source}")

    def stop_stream(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)
            self.worker = None
            self.info.setText("已停止")

    # ---------------------------------------------------------------- 刷新
    def on_stream_frame(self, frame, counter: dict):
        self.show_frame(frame)
        self.last_frame = frame
        self.last_counter = Counter(counter)
        rows = []
        for cls, n in sorted(counter.items()):
            rows.append((self.detector.names.get(cls, str(cls)), n, "-"))
        self.table.setRowCount(len(rows))
        for r, (name, n, conf) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(str(name)))
            self.table.setItem(r, 1, QTableWidgetItem(str(n)))
            self.table.setItem(r, 2, QTableWidgetItem(str(conf)))

    def show_frame(self, frame):
        self.last_frame = frame
        img = to_qimage(frame)
        pix = QPixmap.fromImage(img).scaled(
            self.view.width(), self.view.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.view.setPixmap(pix)

    def update_table(self, dets, counter: Counter):
        stats = {}
        for d in dets:
            cls = d["cls"]
            stats.setdefault(cls, []).append(d["conf"])
        self.table.setRowCount(len(stats))
        for r, cls in enumerate(sorted(stats)):
            self.table.setItem(r, 0, QTableWidgetItem(str(self.detector.names.get(cls, cls))))
            self.table.setItem(r, 1, QTableWidgetItem(str(len(stats[cls]))))
            self.table.setItem(r, 2, QTableWidgetItem(f"{max(stats[cls]):.2f}"))

    def export_csv(self):
        if not self.last_counter:
            QMessageBox.information(self, "没有数据", "先跑一张图或一路视频再来导出")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存报表", "detections.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["类别", "数量"])
            for cls, n in self.last_counter.items():
                writer.writerow([self.detector.names.get(cls, cls), n])
            writer.writerow(["合计", sum(self.last_counter.values())])
        self.info.setText(f"已导出：{path}")

    def closeEvent(self, event):
        self.stop_stream()
        super().closeEvent(event)


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--slice", dest="slice_size", type=int, default=0)
    p.add_argument("--overlap", type=float, default=0.2)
    args, _ = p.parse_known_args()

    app = QApplication(sys.argv)
    win = MainWindow(args.weights, args.slice_size, args.overlap)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
