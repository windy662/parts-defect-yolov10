"""推理入口：图片 / 目录 / 视频 / 摄像头，可选滑窗切片。

叶斯推理路径：
    image  -> run_infer(image)  -> draw -> save
    video  -> 逐帧 run_infer  -> 写输出视频 / 实时窗口
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from sliding import merge_detections, plan_tiles, remap
from utils.vis import draw_detections, put_summary

IMG_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class Detector:
    """包一层 ultralytics 模型，统一「有没有切片」两种推理。"""

    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5, device: str = ""):
        from ultralytics import YOLO  # 延迟导入

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.names: Dict[int, str] = self.model.names

    def _predict(self, imgs: Sequence[np.ndarray]) -> List[List[Dict]]:
        results = self.model.predict(
            list(imgs), conf=self.conf, iou=self.iou, verbose=False,
            device=self.device or None,
        )
        batch: List[List[Dict]] = []
        for r in results:
            dets = []
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                batch.append(dets)
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, confs):
                dets.append({"cls": int(c), "conf": float(s), "xyxy": [float(x1), float(y1), float(x2), float(y2)]})
            batch.append(dets)
        return batch

    def infer(self, image: np.ndarray, slice_size: int = 0, overlap: float = 0.2) -> List[Dict]:
        if slice_size <= 0:
            return self._predict([image])[0]
        h, w = image.shape[:2]
        tiles = plan_tiles(w, h, tile=slice_size, overlap=overlap)
        crops = [image[t.y:t.y + t.h, t.x:t.x + t.w] for t in tiles]
        raw: List[Dict] = []
        for tile, dets in zip(tiles, self._predict(crops)):
            raw.extend(remap(dets, tile))
        return merge_detections(raw, iou_thr=self.iou)


def iter_sources(source: str) -> List[Path]:
    p = Path(source)
    if p.is_dir():
        return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_SUFFIX)
    return [p]


def run_images(det: Detector, source: str, args) -> Counter:
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total: Counter = Counter()
    for img_path in iter_sources(source):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"跳过（读不出图）：{img_path}")
            continue
        t0 = time.time()
        dets = det.infer(image, slice_size=args.slice_size, overlap=args.overlap)
        cost = (time.time() - t0) * 1000
        counter = draw_detections(image, dets, det.names)
        put_summary(image, counter, det.names)
        cv2.putText(image, f"{cost:.0f} ms", (image.shape[1] - 120, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        dst = out_dir / f"{img_path.stem}_pred{img_path.suffix}"
        cv2.imwrite(str(dst), image)
        total.update(counter)
        rows.append({
            "image": img_path.name,
            "defects": sum(counter.values()),
            "ms": round(cost, 1),
            **{det.names.get(c, str(c)): n for c, n in counter.items()},
        })
        print(f"{img_path.name}: {sum(counter.values())} 个缺陷, {cost:.0f} ms -> {dst.name}")

    if args.save_csv and rows:
        csv_path = out_dir / "detections.csv"
        keys = sorted({k for r in rows for k in r})
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(f"报表：{csv_path}")
    return total


def run_stream(det: Detector, source, args) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"打不开视频源：{source}")
    writer = None
    if args.save_video:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(
            str(out_dir / "pred.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
    last = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = det.infer(frame, slice_size=args.slice_size, overlap=args.overlap)
        counter = draw_detections(frame, dets, det.names)
        put_summary(frame, counter, det.names)
        fps_now = 1.0 / max(1e-6, time.time() - last)
        last = time.time()
        cv2.putText(frame, f"{fps_now:.1f} FPS", (frame.shape[1] - 130, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if writer is not None:
            writer.write(frame)
        if args.show:
            cv2.imshow("parts-defect", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        elif not args.save_video:
            print(f"{sum(counter.values())} 个缺陷", end="\r")
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main() -> int:
    p = argparse.ArgumentParser(description="零件表面缺陷检测推理")
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="图片 / 目录 / 视频路径 / 摄像头编号（0）")
    p.add_argument("--slice", dest="slice_size", type=int, default=0,
                   help="切片尺寸，0 表示整图推理（小缺陷建议 640）")
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", default="")
    p.add_argument("--save-dir", default="outputs")
    p.add_argument("--save-csv", action="store_true")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    det = Detector(args.weights, conf=args.conf, iou=args.iou, device=args.device)
    src = args.source
    if src.isdigit():
        run_stream(det, int(src), args)
    elif Path(src).suffix.lower() in IMG_SUFFIX or Path(src).is_dir():
        total = run_images(det, src, args)
        print("汇总：", dict(total))
    else:
        run_stream(det, src, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
