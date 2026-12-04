"""训练入口：数据集自检 + 两段式迁移学习 + 早停。

两段式的原因：数据集只有 2k 张左右，一上来全参微调容易把预训练特征冲掉。
先冻结 backbone 预热几个 epoch 让 head 适配，再解冻全量训练。
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


def load_data_cfg(path: str | Path) -> Dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "names" not in cfg or "path" not in cfg:
        raise ValueError(f"{path} 缺少 path / names 字段")
    return cfg


def _label_dir(root: Path, split: str) -> Path:
    """train -> images/train 对应 labels/train。"""
    return root / "labels" / split


def collect_stats(root: Path, split: str) -> Tuple[Counter, int, int]:
    """返回 (每类框数, 图片数, 空标签图片数)。"""
    labels = _label_dir(root, split)
    if not labels.exists():
        raise FileNotFoundError(f"找不到标签目录：{labels}")
    counter: Counter = Counter()
    images = 0
    empty = 0
    for txt in sorted(labels.glob("*.txt")):
        images += 1
        lines = [ln for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty += 1
            continue
        for ln in lines:
            counter[int(ln.split()[0])] += 1
    return counter, images, empty


def check_dataset(cfg: Dict) -> None:
    root = Path(cfg["path"])
    names = cfg["names"]
    print(f"数据集根目录：{root.resolve()}")
    print(f"类别：{len(names)} 类 -> {list(names.values())}")
    print()
    for split in ("train", "val", "test"):
        try:
            counter, images, empty = collect_stats(root, split)
        except FileNotFoundError as exc:
            print(f"[{split}] 跳过：{exc}")
            continue
        total = sum(counter.values()) or 1
        print(f"[{split}] 图片 {images} 张，框 {total} 个，空标签 {empty} 张")
        for cid in sorted(names):
            n = counter.get(cid, 0)
            bar = "█" * max(0, int(round(n / total * 40)))
            print(f"  {cid} {names[cid]:<9} {n:>6}  {n / total * 100:5.1f}%  {bar}")
        counts = [counter.get(cid, 0) for cid in sorted(names)]
        positive = [c for c in counts if c > 0]
        if positive and max(positive) / max(1, min(positive)) >= 3:
            print("  ⚠ 类别不均衡（最多/最少 >= 3），建议对稀有类过采样或加权")
        missing = [names[cid] for cid in sorted(names) if counter.get(cid, 0) == 0]
        if missing:
            print(f"  ⚠ 以下类别在该 split 没有样本：{missing}")
        print()


def train_stage(
    weights: str,
    data: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    patience: int,
    project: str,
    name: str,
    freeze: int = 0,
) -> str:
    from ultralytics import YOLO  # 延迟导入，--check-only 时不需要装 torch

    model = YOLO(weights)
    model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        patience=patience,
        project=project,
        name=name,
        exist_ok=True,
        freeze=freeze,
        cos_lr=True,
        close_mosaic=10,
        # 小样本缺陷检测常用的增强组合
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        workers=4,
        verbose=True,
    )
    return str(Path(project) / name / "weights" / "best.pt")


def main() -> int:
    p = argparse.ArgumentParser(description="YOLOv10 缺陷检测训练")
    p.add_argument("--data", default="configs/defect.yaml")
    p.add_argument("--weights", default="yolov10n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup-epochs", type=int, default=5, help="冻结 backbone 的预热轮数，0 表示跳过")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="0 / 0,1 / cpu")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--project", default="runs/defect")
    p.add_argument("--name", default="exp")
    p.add_argument("--check-only", action="store_true", help="只做数据集自检")
    args = p.parse_args()

    cfg = load_data_cfg(args.data)
    check_dataset(cfg)
    if args.check_only:
        return 0

    weight_path = args.weights
    if args.warmup_epochs > 0:
        print(f"== 阶段 1/2：冻结 backbone 预热 {args.warmup_epochs} epochs ==")
        weight_path = train_stage(
            args.weights, args.data, args.warmup_epochs, args.imgsz, args.batch,
            args.device, args.patience, args.project, f"{args.name}_warmup", freeze=10,
        )
        print(f"预热完成，权重：{weight_path}")

    print(f"== 阶段 2/2：全量微调 {args.epochs} epochs ==")
    best = train_stage(
        weight_path, args.data, args.epochs, args.imgsz, args.batch,
        args.device, args.patience, args.project, args.name, freeze=0,
    )
    print(f"训练完成，best 权重：{best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
