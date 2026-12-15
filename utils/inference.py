import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import rasterio as rio
import torch

from utils.augmentation import BaseAugmentaion
from utils.dataset import SegDataset
from utils.raster_slice import raster_slice
from utils.stats import compute_mean_std

_TILE_COORDS = re.compile(r"_(\d+)_(\d+)_(\d+)_(\d+)$")
_CLASS_LIMIT = 256  # uint8 输出可表示的类别索引为 0..255


def _collate(batch):
    """堆叠影像张量，并把每块的路径展平成一个列表。"""
    return {
        "image": torch.stack([sample["image"] for sample in batch]),
        "path": [p for sample in batch for p in sample["path"]],
    }


def _tile_window(name):
    """从 raster_slice 切片名解析 (x, y, width, height)。"""
    match = _TILE_COORDS.search(Path(name).stem)
    if match is None:
        raise ValueError(f"Cannot parse tile coordinates from {name!r}.")
    return tuple(int(value) for value in match.groups())


def predict(img, outfile, lmodel, winsize, overlap=8, trans=None, mean=None, std=None,
            batch_size=1, num_workers=0):
    """对大幅面影像做分块推理，输出单波段类别索引栅格（nodata=0）。

    每块独立预测；同一像素被多个块覆盖时，取概率最大的类别（二分类为
    sigmoid 概率，多分类为 softmax 概率）。拼接采用流式 best-label，内存
    为一幅 float32 得分图 + 一幅 uint8 结果图，与切片数量无关。

    Args:
        img: 输入影像路径。
        outfile: 输出路径；``.geojson`` 后缀时先写临时 tif 再 gdal_polygonize。
        lmodel: 模型；输入 (B, C, winsize, winsize)，输出同尺寸 logits。
        winsize: 切片尺寸，必须是 32 的倍数，且不大于影像宽高。
        overlap: 相邻切片重叠像素数。
        trans: 自定义预处理；与 ``mean``/``std`` 互斥。默认 ``None`` 时按
            ``mean``/``std`` 以 ``BaseAugmentaion``（``max_pixel_value=1``）
            构造，即按原始像素值做 ``(img - mean) / std`` 标准化。
        mean: 归一化 mean（原始像素值，与 ``compute_mean_std`` 输出一致，
            训练集统计值最佳）；默认对输入影像调用 ``compute_mean_std``。
        std: 归一化 std（原始像素值）；与 ``mean`` 同时给出。
        batch_size: 推理批大小。
        num_workers: DataLoader 工作进程数。
    """
    img_path = Path(img)
    out_path = Path(outfile)
    to_geojson = out_path.suffix.lower() == ".geojson"
    tif_path = out_path.with_suffix(".tif") if to_geojson else out_path

    if winsize % 32 != 0:
        raise ValueError(
            f"winsize ({winsize}) must be a multiple of 32; the DINOv3 model "
            "requires tile sizes divisible by 32."
        )
    if not 0 <= overlap < winsize:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < winsize ({winsize}).")
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be provided together.")
    if trans is not None and mean is not None:
        raise ValueError("pass either trans or mean/std, not both.")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lmodel = lmodel.to(device).eval()

    with rio.open(img_path) as src:
        height, width = src.height, src.width
        profile = src.profile
    if winsize > height or winsize > width:
        raise ValueError(
            f"Image size ({width} x {height}) is smaller than winsize ({winsize}); "
            "predict does not pad, so the image must be at least winsize x winsize."
        )

    if trans is None:
        if mean is None:
            mean, std = compute_mean_std(img_path)
        mean = [float(v) for v in np.ravel(mean)]
        std = [float(v) for v in np.ravel(std)]
        trans = BaseAugmentaion()(mean=mean, std=std, mode="val", max_pixel_value=1.0)

    tmpd = Path(tempfile.mkdtemp(dir=img_path.parent, prefix=".dinoseg_infer_"))
    try:
        tiles_dir = tmpd / "test" / "images"
        tiles_dir.mkdir(parents=True)
        raster_slice(tiles_dir, str(img_path), winsize=winsize, overlap=overlap, ignore_value=0)

        dataset = SegDataset(str(tmpd), trans, "test", [img_path.suffix] * 2)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=device != "cpu",
            collate_fn=_collate,
        )

        best_score = np.full((height, width), -np.inf, dtype=np.float32)
        best_label = np.zeros((height, width), dtype=np.uint8)
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                logits = lmodel(images)
                if tuple(logits.shape[-2:]) != tuple(images.shape[-2:]):
                    raise ValueError(
                        f"Model output size {tuple(logits.shape[-2:])} does not match "
                        f"tile size {tuple(images.shape[-2:])}; predict expects "
                        "full-resolution logits per tile."
                    )
                if logits.shape[1] == 1:
                    score = torch.sigmoid(logits[:, 0])
                    label = (score > 0.5).to(torch.uint8)
                else:
                    if logits.shape[1] > _CLASS_LIMIT:
                        raise ValueError(
                            f"num_classes ({logits.shape[1]}) exceeds {_CLASS_LIMIT}; "
                            "uint8 output cannot store the class ids."
                        )
                    score, label = logits.softmax(dim=1).max(dim=1)
                    label = label.to(torch.uint8)
                scores = score.float().cpu().numpy()
                labels = label.cpu().numpy()
                for name, tile_score, tile_label in zip(batch["path"], scores, labels):
                    x, y, tile_w, tile_h = _tile_window(name)
                    win_score = best_score[y:y + tile_h, x:x + tile_w]
                    update = tile_score > win_score
                    win_score[update] = tile_score[update]
                    best_label[y:y + tile_h, x:x + tile_w][update] = tile_label[update]

        profile.update(count=1, dtype=rio.uint8, nodata=0)
        with rio.open(tif_path, "w", **profile) as dst:
            dst.write(best_label, 1)

        if to_geojson:
            subprocess.run(
                ["gdal_polygonize", "-q", str(tif_path), str(out_path), out_path.stem],
                check=True,
            )
            os.remove(tif_path)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
