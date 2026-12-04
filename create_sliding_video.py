"""生成「切片 + 逐片结果 + 合并结果」的复盘视频。

跑一次切片推理，把过程渲染成视频，方便判断到底是哪一片漏掉了缺陷。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from sliding import merge_detections, plan_tiles, remap, Tile
from utils.vis import CLASS_COLORS, draw_detections, draw_tiles


def load_first_frame(source: str) -> np.ndarray:
    """图片直接读；视频取第一帧。"""
    p = Path(source)
    if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(str(p))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"读不出视频首帧：{source}")
        return frame
    img = cv2.imread(str(p))
    if img is None:
        raise SystemExit(f"读不出图片：{source}")
    return img


def detect_tiles(model, image: np.ndarray, tiles, conf: float, iou: float):
    crops = [image[t.y:t.y + t.h, t.x:t.x + t.w] for t in tiles]
    results = model.predict(crops, conf=conf, iou=iou, verbose=False)
    per_tile = []
    for r in results:
        dets = []
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            sc = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, sc):
                dets.append({"cls": int(c), "conf": float(s),
                             "xyxy": [float(x1), float(y1), float(x2), float(y2)]})
        per_tile.append(dets)
    return per_tile


def build_canvas(image: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """大图缩到可写视频的尺寸，同时给出缩放比。"""
    h, w = image.shape[:2]
    if w <= max_width:
        return image.copy()
    scale = max_width / w
    return cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser(description="切片推理复盘视频")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="图片或视频路径")
    ap.add_argument("--slice", dest="slice_size", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/sliding_review.mp4")
    ap.add_argument("--hold", type=int, default=12, help="每步停留帧数")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    image = load_first_frame(args.source)
    h, w = image.shape[:2]
    tiles = plan_tiles(w, h, tile=args.slice_size, overlap=args.overlap)
    print(f"原图 {w}x{h} -> {len(tiles)} 片（{args.slice_size}px, overlap={args.overlap}）")

    per_tile = detect_tiles(model, image, tiles, args.conf, args.iou)
    raw: List[dict] = []
    for tile, dets in zip(tiles, per_tile):
        raw.extend(remap(dets, tile))
    merged = merge_detections(raw, iou_thr=args.iou)
    print(f"切片原始框 {len(raw)} 个 -> 合并后 {len(merged)} 个")

    canvas = build_canvas(image, max_width=1280)
    scale = canvas.shape[1] / w
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 12,
                             (canvas.shape[1], canvas.shape[0]))

    def put(frame, text: str, y: int = 40):
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        return frame

    # 阶段 1：网格 + 逐片累积检测
    scaled_tiles = [
        Tile(x=int(t.x * scale), y=int(t.y * scale), w=int(t.w * scale), h=int(t.h * scale))
        for t in tiles
    ]
    for step in range(len(tiles) + 1):
        frame = canvas.copy()
        draw_tiles(frame, scaled_tiles)
        acc = []
        for tile, dets in zip(tiles[:step], per_tile[:step]):
            acc.extend(remap(dets, tile))
        for d in acc:
            x1, y1, x2, y2 = [int(v * scale) for v in d["xyxy"]]
            color = CLASS_COLORS.get(d["cls"], (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        put(frame, f"tile {step}/{len(tiles)}  raw dets: {len(acc)}")
        for _ in range(args.hold):
            writer.write(frame)

    # 阶段 2：合并后的最终结果
    final = canvas.copy()
    for d in merged:
        x1, y1, x2, y2 = [int(v * scale) for v in d["xyxy"]]
        color = CLASS_COLORS.get(d["cls"], (200, 200, 200))
        cv2.rectangle(final, (x1, y1), (x2, y2), color, 3)
        cv2.putText(final, f"{model.names.get(d['cls'], d['cls'])} {d['conf']:.2f}",
                    (x1 + 3, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    put(final, f"merged after NMS: {len(merged)}")
    for _ in range(args.hold * 4):
        writer.write(final)

    writer.release()
    print(f"复盘视频已写出：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
