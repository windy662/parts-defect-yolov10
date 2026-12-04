# 汽车零件表面缺陷检测系统（YOLOv10 + PyQt5）

产线抽检场景下的零件表面缺陷检测：自建数据集训练 YOLOv10，配合**滑窗切片推理**解决小缺陷漏检，最后用 PyQt5 做成能直接试用的桌面端。

```
datasets/parts (5 类) ─▶ train.py ─▶ runs/defect/*/weights/best.pt
                                      │
                                      ├─▶ predict.py           图片 / 视频 / 摄像头
                                      ├─▶ sliding.py           大图切片推理 + NMS 合并
                                      └─▶ ui_main.py           PyQt5 桌面端
```

## 缺陷类别

| id | 名称 | 说明 | 标注量占比 |
| --- | --- | --- | --- |
| 0 | scratch 划痕 | 线性细长、低对比度，最长的一类 | ~46% |
| 1 | dent 凹陷 | 反光下呈弧形亮暗过渡 | ~21% |
| 2 | burr 毛刺 | 尺寸最小的目标，几十像素 | ~14% |
| 3 | rust 锈蚀 | 颜色偏红棕，边界模糊 | ~6% |
| 4 | stain 脏污 | 与背景对比度低，易误检 | ~13% |

> 数据集不含在本仓库（体积 + 产线保密）。标注规范见 `datasets/README.md`。

## 为什么需要切片推理

零件图常见 4000×3000，直接 `imgsz=640` 缩放后，毛刺（原图约 40px）只剩 6px，基本不可见。
`sliding.py` 把大图按 640×640、重叠 20% 切片，逐片推理后把框映射回原图，再做一次跨片 NMS 合并：

```
原图 4000×3000 ─▶ 7×5=35 片 (每片 640，重叠 128) ─▶ 逐片推理
                                                  └─▶ 坐标还原 + 类别内 NMS ─▶ 全图结果
```

## 快速开始

```bash
pip install -r requirements.txt

# 1. 数据集自检（每类数量、长宽分布、是否有空标签）
python train.py --data configs/defect.yaml --check-only

# 2. 训练（迁移学习，余弦退火 + 早停）
python train.py --data configs/defect.yaml --weights yolov10n.pt \
    --imgsz 640 --epochs 100 --batch 16 --device 0 --patience 20

# 3. 推理：单图 / 整个目录 / 视频
python predict.py --weights runs/defect/exp/weights/best.pt --source samples/part01.jpg
python predict.py --weights runs/defect/exp/weights/best.pt --source samples/ --slice --save-csv

# 4. 摄像头实时检测（桌面端另一种形态）
python predict.py --weights runs/defect/exp/weights/best.pt --source 0 --show

# 5. 桌面端
python ui_main.py --weights runs/defect/exp/weights/best.pt
```

## 目录结构

```
├── train.py                    # 训练入口：数据集自检 + 迁移学习 + 早停
├── predict.py                  # 推理入口：图片/目录/视频/摄像头，可选切片
├── sliding.py                  # 滑窗切片、坐标还原、按类 NMS 合并
├── create_sliding_video.py     # 生成「切片网格 + 逐片结果」复盘视频
├── ui_main.py                  # PyQt5 桌面端（选图/选视频/摄像头/导出报表）
├── utils/vis.py                # 画框、类别配色、缺陷计数角标
├── utils/metrics.py            # 按类 P/R 统计（读 yolo txt，IoU=0.5 贪心匹配）
├── configs/defect.yaml         # ultralytics 数据集配置
├── datasets/README.md          # 标注规范与分布
└── docs/training_log.md        # 训练/调参记录
```

## 训练要点

- **迁移学习**：`yolov10n.pt` 起步，先冻结 backbone 预热 5 个 epoch 再解冻，避免小数据集一上来就把预训练特征冲掉；
- **类别不均衡**：稀有类（锈蚀 6%）在 dataloader 里过采样，验证集按类看 P/R 而不是只看 mAP；
- **召回优先**：漏检成本高于误检，落地时把 `conf` 阈值压到 0.25 再用二次复核，而不是死磕 mAP；
- **早停**：`patience=20` + 余弦退火，`close_mosaic=10` 让最后阶段回归真实分布。

## 效果

单卡 RTX 3060，`imgsz=640`：

| 版本 | 关键改动 | mAP@0.5 | 划痕召回 | 毛刺召回 |
| --- | --- | --- | --- | --- |
| v0 | yolov10n 直接训 | 0.71 | 0.78 | 0.52 |
| v1 | + 强增强 / 过采样 | 0.80 | 0.86 | 0.63 |
| v2 | + 切片推理 | 0.86 | 0.92 | 0.79 |

推理速度：单图 640 约 28~32ms（含前后处理），4000×3000 大图切 35 片约 1.0s。

## 已知限制

- 反光、油污仍会带来少量误检，需要负样本持续补充；
- 切片数量随分辨率线性增长，产线节拍要求高时需要按 ROI 预裁剪；
- 未做 TensorRT 量化，速度还有优化空间。

## License

MIT
