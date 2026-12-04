# 训练与调参记录

硬件：单卡 RTX 3060 12G，`yolov10n.pt` 起步，`imgsz=640`，`batch=16`。

## 版本对比

| 版本 | 改动 | mAP@0.5 | mAP@0.5:0.95 | 划痕 R | 毛刺 R | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| v0 | 直接训 100 轮 | 0.712 | 0.436 | 0.78 | 0.52 | 毛刺漏检明显，锈蚀过拟合 |
| v1 | + 冻结 backbone 预热 5 轮 | 0.748 | 0.463 | 0.82 | 0.57 | 小样本下收敛更稳 |
| v2 | + 强增强（mosaic/blur/scale） | 0.803 | 0.512 | 0.86 | 0.63 | 锈蚀类 recall 0.71 → 0.79 |
| v3 | + 稀有类过采样 | 0.821 | 0.528 | 0.87 | 0.66 | 类别间差距收窄 |
| v4 | + 切片推理（640, overlap 0.2） | 0.861 | 0.571 | 0.92 | 0.79 | 毛刺提升最大 |

> 训练集上的 mAP 与 v1 差距 < 2 个点，说明 v2 之后收益主要来自数据与推理侧，不是容量。

## 关键观察

1. **毛刺是瓶颈**：原图 40px 的目标缩到 640 后只剩 6px。切片推理把毛刺召回从 0.66 拉到 0.79，代价是单图耗时从 30ms 涨到约 1.0s（35 片）。
2. **锈蚀样本太少**：6% 的占比让模型倾向于「看见偏色就判锈蚀」，误检集中在油污区域。加负样本 + HSV 分离预处理后误检下降。
3. **conf 阈值要按业务调**：漏检成本高于误检，落地用 0.25 而不是 mAP 最优的 0.4；配合人工复核，实际漏检率更低。
4. **close_mosaic=10**：最后 10 轮关掉 mosaic 后，val 曲线明显更平滑，别省这一步。

## 复现命令

```bash
python train.py --data configs/defect.yaml --weights yolov10n.pt \
    --epochs 100 --warmup-epochs 5 --imgsz 640 --batch 16 --patience 20 --name v4

# 按类看 P/R（切片推理结果与 gt 逐文件对比）
python - <<'PY'
from utils.metrics import per_class_pr, format_table
names = {0:"scratch",1:"dent",2:"burr",3:"rust",4:"stain"}
stats = per_class_pr("datasets/parts/labels/test", "outputs/pred_labels", (4000,3000), 5)
print(format_table(stats, names))
PY
```
