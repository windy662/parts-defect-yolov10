"""滑窗切片推理：解决小缺陷在大图上被缩放丢失的问题。

核心三件事：
1. plan_tiles —— 按 640 + 重叠率铺网格，边缘对齐；
2. remap —— 把每片的检测框映射回原图坐标；
3. merge_detections —— 类别内 NMS，合并重叠区域重复检出的框。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    w: int
    h: int

    def as_xyxy(self) -> List[int]:
        return [self.x, self.y, self.x + self.w, self.y + self.h]


def plan_tiles(
    width: int,
    height: int,
    tile: int = 640,
    overlap: float = 0.2,
    min_tile: int = 320,
) -> List[Tile]:
    """铺切片网格。

    overlap 是相邻切片的重叠比例（0.2 表示重叠 128px），
    最后一行/列不足 min_tile 时向前贴边，避免出现细条切片。
    """
    if width <= 0 or height <= 0:
        raise ValueError("图像尺寸必须为正")
    if not 0 <= overlap < 1:
        raise ValueError("overlap 需在 [0, 1) 区间")

    step = max(1, int(round(tile * (1 - overlap))))
    tiles: List[Tile] = []

    def starts(total: int) -> List[int]:
        if total <= tile:
            return [0]
        pts = list(range(0, total - tile + 1, step))
        if pts[-1] + tile < total:
            pts.append(total - tile)
        # 末尾允许略微加大重叠，但不要出现不足 min_tile 的条
        if len(pts) > 1 and pts[-1] - pts[-2] < min_tile:
            pts.pop(-2)
        return pts

    for y in starts(height):
        for x in starts(width):
            w = min(tile, width - x)
            h = min(tile, height - y)
            tiles.append(Tile(x=x, y=y, w=w, h=h))
    return tiles


def remap(dets: Sequence[Dict], tile: Tile) -> List[Dict]:
    """把切片内坐标平移到原图。dets 的 xyxy 是相对切片的绝对像素。"""
    out: List[Dict] = []
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        out.append({
            "cls": int(d["cls"]),
            "conf": float(d["conf"]),
            "xyxy": [x1 + tile.x, y1 + tile.y, x2 + tile.x, y2 + tile.y],
        })
    return out


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(dets: List[Dict], iou_thr: float = 0.5) -> List[Dict]:
    """单类 NMS，按 conf 从高到低贪心保留。"""
    keep: List[Dict] = []
    for d in sorted(dets, key=lambda x: x["conf"], reverse=True):
        if all(iou(d["xyxy"], k["xyxy"]) <= iou_thr for k in keep):
            keep.append(d)
    return keep


def merge_detections(
    dets: Sequence[Dict],
    iou_thr: float = 0.5,
    max_det: int = 300,
) -> List[Dict]:
    """跨片合并：先按类别分组做 NMS，再整体按 conf 截断。"""
    by_cls: Dict[int, List[Dict]] = {}
    for d in dets:
        by_cls.setdefault(int(d["cls"]), []).append(d)
    merged: List[Dict] = []
    for cls, items in by_cls.items():
        merged.extend(nms(items, iou_thr=iou_thr))
    merged.sort(key=lambda x: x["conf"], reverse=True)
    return merged[:max_det]
