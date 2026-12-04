"""切片与合并的纯逻辑单测（不依赖模型）。"""
import pytest

from sliding import iou, merge_detections, nms, plan_tiles, remap


def test_plan_tiles_covers_image():
    tiles = plan_tiles(4000, 3000, tile=640, overlap=0.2)
    assert len(tiles) > 1
    # 左上角与右下角都必须被覆盖
    assert tiles[0].x == 0 and tiles[0].y == 0
    assert max(t.x + t.w for t in tiles) == 4000
    assert max(t.y + t.h for t in tiles) == 3000


def test_plan_tiles_small_image_single_tile():
    tiles = plan_tiles(320, 240, tile=640)
    assert len(tiles) == 1
    assert tiles[0].as_xyxy() == [0, 0, 320, 240]


def test_plan_tiles_no_tile_exceeds_size():
    for t in plan_tiles(1920, 1080, tile=640, overlap=0.2):
        assert t.w <= 640 and t.h <= 640


def test_plan_tiles_rejects_bad_args():
    with pytest.raises(ValueError):
        plan_tiles(0, 100)
    with pytest.raises(ValueError):
        plan_tiles(100, 100, overlap=1.5)


def test_remap_offsets_box():
    dets = [{"cls": 2, "conf": 0.8, "xyxy": [10, 20, 50, 60]}]
    out = remap(dets, plan_tiles(1000, 1000, tile=640)[0])
    assert out[0]["xyxy"] == [10, 20, 50, 60]
    from sliding import Tile
    out2 = remap(dets, Tile(x=100, y=200, w=640, h=640))
    assert out2[0]["xyxy"] == [110, 220, 150, 260]


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3, abs=1e-6)


def test_nms_keeps_highest_conf():
    dets = [
        {"cls": 0, "conf": 0.9, "xyxy": [0, 0, 100, 100]},
        {"cls": 0, "conf": 0.8, "xyxy": [5, 5, 100, 100]},
        {"cls": 0, "conf": 0.7, "xyxy": [300, 300, 400, 400]},
    ]
    keep = nms(dets, iou_thr=0.5)
    assert len(keep) == 2
    assert keep[0]["conf"] == 0.9


def test_merge_dedupes_across_tiles_but_keeps_classes():
    dets = [
        {"cls": 0, "conf": 0.9, "xyxy": [100, 100, 160, 160]},
        {"cls": 0, "conf": 0.6, "xyxy": [102, 101, 161, 162]},   # 相邻切片重复检出
        {"cls": 3, "conf": 0.5, "xyxy": [100, 100, 160, 160]},   # 同类位置但不同类
    ]
    merged = merge_detections(dets, iou_thr=0.5)
    assert len(merged) == 2
    assert {m["cls"] for m in merged} == {0, 3}


def test_merge_respects_max_det():
    dets = [{"cls": 0, "conf": 0.5 + i * 1e-3, "xyxy": [i * 50, 0, i * 50 + 10, 10]} for i in range(20)]
    merged = merge_detections(dets, iou_thr=0.5, max_det=5)
    assert len(merged) == 5
