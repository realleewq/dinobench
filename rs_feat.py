#!/usr/bin/env python3
"""Visualize DINOv3 patch features of a large image as PCA RGB maps.

Command-line wrapper around :func:`utils.visualize_feat.visualize_features`:
the image is split into non-overlapping ``--tile-size`` tiles, each requested
transformer block is pushed through the frozen ViT, the stitched feature maps
are reduced to 3 principal components and mapped to RGB with
``sigmoid(2 * x)``, and one ``.pca.png`` per layer is written (resolution
``H/16 x W/16``).

Example::

    python rs_feat.py --input /data/scene.tif --layers 4 11 17 23

    # single final layer, keep raw features too, faster bf16 forward
    python rs_feat.py --input /data/scene.tif --output-dir feat_vis \
        --save-feats --bf16

    # PNGs upscaled back to the original image size (display only)
    python rs_feat.py --input /data/scene.tif --layers 23 --full-res

Notes
-----
* Tile size changes the features (RoPE is normalized per tile): results are
  only comparable across runs with the same ``--tile-size``/``--batch-size``.
* Memory is ``num_layers x C x (H/16) x (W/16) x 4`` bytes on CPU RAM; the
  module logs the estimate and warns above 8 GiB per map set.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.visualize_feat import ARCHITECTURES, ARCH_DEPTH, visualize_features  # noqa: E402


def _fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="大幅影像 DINOv3 patch 特征 PCA 可视化（每层一张 RGB PNG）。",
    )
    parser.add_argument("--input", type=Path, required=True, help="输入影像（GeoTIFF 走 rasterio，其余走 Pillow）")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="输出目录（默认 <输入名>_feat_vis，与输入同级）")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="vitl16_sat")
    parser.add_argument("--weights", type=Path, default=None,
                        help="本地 ViT 权重；默认使用 torch hub 缓存的预训练权重")
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="0-based transformer block 序号（默认最后一层；常用 4 11 17 23）")
    parser.add_argument("--tile-size", type=int, default=512, help="切片尺寸，须为 16 的倍数（默认 512）")
    parser.add_argument("--batch-size", type=int, default=8, help="每批切片数（默认 8）")
    parser.add_argument("--bands", type=int, nargs="+", default=None,
                        help="0-based 波段序号（默认 0 1 2；单波段自动复制为 RGB）")
    parser.add_argument("--device", default=None, help="默认 cuda（可用时）否则 cpu")
    parser.add_argument("--bf16", action="store_true", help="bf16 autocast 前向（仅 CUDA，更快）")
    parser.add_argument("--seed", type=int, default=0, help="PCA 采样子集种子（默认 0）")
    parser.add_argument("--pca-samples", type=int, default=200_000, help="PCA 拟合使用的 token 上限")
    parser.add_argument("--save-feats", action="store_true", help="同时保存 float32 特征图 (.feats.pt)")
    parser.add_argument("--full-res", action="store_true",
                        help="保存的 PNG 以最近邻放大回原图尺寸（仅显示用，特征网格仍为 1/16）")
    parser.add_argument("--no-progress", action="store_true", help="关闭 tqdm 进度条")
    args = parser.parse_args(argv)

    if args.tile_size % 16:
        parser.error(f"--tile-size must be a multiple of 16, got {args.tile_size}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.pca_samples < 1:
        parser.error(f"--pca-samples must be >= 1, got {args.pca_samples}")
    if args.layers is not None:
        depth = ARCH_DEPTH[args.arch]
        bad = [layer for layer in args.layers if not 0 <= layer < depth]
        if bad:
            parser.error(f"--layers {bad} out of range for {args.arch} (depth {depth})")
    if args.bands is not None:
        bad = [band for band in args.bands if band < 0]
        if bad:
            parser.error(f"--bands must be >= 0, got {bad}")
    if args.bf16 and (args.device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cpu"):
        parser.error("--bf16 requires a CUDA device")
    if not args.input.is_file():
        _fail(f"--input not found: {args.input}")
    return args


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir or args.input.with_name(f"{args.input.stem}_feat_vis")

    results = visualize_features(
        input_path=args.input,
        output_dir=output_dir,
        arch=args.arch,
        weights=args.weights,
        layers=args.layers,
        tile_size=args.tile_size,
        batch_size=args.batch_size,
        bands=tuple(args.bands) if args.bands is not None else (0, 1, 2),
        device=device,
        bf16=args.bf16,
        seed=args.seed,
        pca_samples=args.pca_samples,
        save_feats=args.save_feats,
        full_res=args.full_res,
        progress=not args.no_progress,
    )

    for layer, entry in sorted(results.items()):
        line = f"layer {layer}: {entry['rgb'].shape[:2]} -> {entry['png_path']}"
        if entry["feats_path"] is not None:
            line += f" + {entry['feats_path']}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
