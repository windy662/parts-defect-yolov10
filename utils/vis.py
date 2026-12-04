"""可视化工具：类别配色、画框、缺陷计数角标、切片网格。"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

import cv2

# BGR
CLASS_COLORS = {
    0: (60, 76, 231),    # 划痕 - 红
    1: (219, 152, 52),   # 凹陷 - 蓝
    2: (86, 185, 255),   # 毛刺 - 橙
    3: (60, 120, 60),    # 锈蚀 - 绿
    4: (200, 120, 200),  # 脏污 - 紫
}
DEFAULT_COLOR = (160, 160, 160)


def color_for(cls: int) -> tuple:
    return CLASS_COLORS.get(int(cls), DEFAULT_COLOR)


def draw_detections(
    img,
    dets: Sequence[Dict],
    names: Dict[int, str],
    thickness: int = 2,
    show_conf: bool = True,
):
    """在图上画框 + 标签，返回统计后的类别计数。"""
    counter: Counter = Counter()
    for d in dets:
        cls = int(d["cls"])
        conf = float(d["conf"])
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        color = color_for(cls)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = f"{names.get(cls, str(cls))} {conf:.2f}" if show_conf else names.get(cls, str(cls))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, ty), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        counter[cls] += 1
    return counter


def put_summary(img, counter: Counter, names: Dict[int, str]):
    """左上角画缺陷计数面板。"""
    lines = [f"{names.get(c, c)}: {n}" for c, n in sorted(counter.items())]
    lines.append(f"total: {sum(counter.values())}")
    h = 22 * len(lines) + 12
    cv2.rectangle(img, (8, 8), (8 + 210, 8 + h), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (18, 32 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_tiles(img, tiles, alpha: float = 0.12):
    """给切片网格加半透明底与序号，复盘用。"""
    overlay = img.copy()
    for i, t in enumerate(tiles):
        cv2.rectangle(overlay, (t.x, t.y), (t.x + t.w, t.y + t.h), (0, 255, 0), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    for i, t in enumerate(tiles):
        cv2.rectangle(img, (t.x, t.y), (t.x + t.w, t.y + t.h), (0, 255, 0), 1)
        cv2.putText(img, f"#{i}", (t.x + 6, t.y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 1, cv2.LINE_AA)
    return img
