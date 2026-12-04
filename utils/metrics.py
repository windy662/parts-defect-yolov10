"""按类评估：读 YOLO txt（gt / pred），IoU=0.5 贪心匹配算 P / R。

为什么不用 ultralytics 的 val 结果：切片推理的预测是「还原到原图的框」，
和官方 val 的对齐方式不同，这里统一按 txt 对比，方便验证切片有没有丢框。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

IoU_THR = 0.5


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def read_txt(path: Path, img_w: int, img_h: int) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    """yolo txt（cls cx cy w h 归一化）-> [(cls, (x1,y1,x2,y2))] 像素坐标。"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:5])
        x1, y1 = (cx - w / 2) * img_w, (cy - h / 2) * img_h
        x2, y2 = (cx + w / 2) * img_w, (cy + h / 2) * img_h
        out.append((cls, (x1, y1, x2, y2)))
    return out


def per_class_pr(
    gt_dir: str | Path,
    pred_dir: str | Path,
    img_size: Tuple[int, int],
    num_classes: int,
) -> Dict[int, Dict[str, float]]:
    """返回 {cls: {tp, fp, fn, precision, recall, f1}}。"""
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    w, h = img_size

    for gt_file in sorted(gt_dir.glob("*.txt")):
        gts = read_txt(gt_file, w, h)
        preds = read_txt(pred_dir / gt_file.name, w, h)
        matched = [False] * len(preds)
        # 按类别分组后再贪心匹配，避免跨类抢框
        for cls, gbox in gts:
            best_i, best_iou = -1, 0.0
            for i, (pcls, pbox) in enumerate(preds):
                if pcls != cls or matched[i]:
                    continue
                v = _iou(gbox, pbox)
                if v > best_iou:
                    best_i, best_iou = i, v
            if best_iou >= IoU_THR:
                matched[best_i] = True
                tp[cls] += 1
            else:
                fn[cls] += 1
        for i, (pcls, _box) in enumerate(preds):
            if not matched[i]:
                fp[pcls] += 1

    out: Dict[int, Dict[str, float]] = {}
    for cls in range(num_classes):
        p_den = tp[cls] + fp[cls]
        r_den = tp[cls] + fn[cls]
        precision = tp[cls] / p_den if p_den else 0.0
        recall = tp[cls] / r_den if r_den else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[cls] = {
            "tp": tp[cls], "fp": fp[cls], "fn": fn[cls],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return out


def format_table(stats: Dict[int, Dict[str, float]], names: Dict[int, str]) -> str:
    head = f"{'class':<12}{'P':>8}{'R':>8}{'F1':>8}{'TP':>6}{'FP':>6}{'FN':>6}"
    lines = [head, "-" * len(head)]
    for cls, s in stats.items():
        lines.append(
            f"{names.get(cls, cls):<12}{s['precision']:>8.3f}{s['recall']:>8.3f}"
            f"{s['f1']:>8.3f}{s['tp']:>6}{s['fp']:>6}{s['fn']:>6}"
        )
    return "\n".join(lines)
